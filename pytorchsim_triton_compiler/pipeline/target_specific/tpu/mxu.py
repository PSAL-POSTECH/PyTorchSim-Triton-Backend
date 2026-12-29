"""mxu: what the matrix unit lowering reads around a dot -- a C proven zero and its dead fill, a loop
reading C run as the epilogue at its last pops (or KEPT_APART with why not), how far a masked operand's
data reaches and who reads C past it, a buffer's uses between two ops, and whether ops must keep their order."""
import sys
from collections import namedtuple

from ... import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ....dialect.pytorchsim import TransferOp, effects_list, effects_on, is_bank_view, is_retyped_view, is_load
from ....support.bank_layout import bank_layout, bank_view, lane_size  # noqa: E402
from ....support.ir_utils import (
    const_int, eval_affine, int_array, is_get_global, is_view, loop_bounds, op_of, producer, touches_data,
    transfer_read, transfer_write, view_source, within, writes_through_this_operand, zero_of)
from ....support.liveness import interval, program_ids  # noqa: E402,F401
from ....support.matmul import KEPT_APART  # noqa: E402
from ....support.math_ops import is_elementwise  # noqa: E402
from ....support.vector_loops import REDUCE_KIND  # noqa: E402

Pops = namedtuple("Pops", "rows words reach")


GemmOperand = namedtuple("GemmOperand", "value vec pad")


ZeroInit = namedtuple("ZeroInit", "dot acc runs fill")


def dead_initializers(inits):
    """The zero fills nothing reads any more before a first-K dot overwrites them."""
    dead, fills = [], []
    for i in inits:
        if not any(i.fill[0] == f for f, _ in fills):
            fills.append(i.fill)
    for fill, runs in fills:
        users = _block_users(_access_buffer(_nest(fill)[1][0]), fill.block)
        for o in _ops_after(fill):
            if not _among(o, users):
                continue
            if any(o == i.dot and i.fill[0] == fill and covers(i.runs, runs) for i in inits):
                dead.append(fill)
            break
    return dead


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


def touched_by(ops):
    """{buffer_root: whether it is written} of the memory `ops`, with what they hold, state they touch; under None,
    memory an op does not name, or all of it, written, for an op that states nothing."""
    from ....support.ir_utils import walk
    out = {}
    for o in [x for op in ops for x in [op] + walk(op)]:
        stated = effects_list(o)
        for mode, resource, v in [("write", "", None)] if stated is None else stated:
            if resource == "":      # memory: a unit's state and a semaphore have a name
                root = None if v is None else buffer_root(v)
                out[root] = out.get(root, False) or mode != "read"
    return out


def conflict(a, b):
    """Whether ops that touch `a` and ops that touch `b` (touched_by) must keep their order: one may write what the
    other touches. Two roots are two buffers only where one is_fresh: two arguments may be one."""
    return any((w or x) and (r is None or s is None or r == s or not (is_fresh(r) or is_fresh(s)))
               for r, w in a.items() for s, x in b.items())


def is_plain(v):
    p = producer(v)
    return isinstance(v.type, ir.MemRefType) and (p is None or not is_view(p))


_Use = namedtuple("_Use", "operand_number")


def _users(v):
    """(op, operand number) of every op that may read or write `v`'s buffer (touches_data), past
    view ops, off the use-lists of each value naming it -- for a global, its every get_global."""
    from ....support.ir_utils import walk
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


# A walk of C's elements run at a dot's pops: after the dot, on what it reads of C (`loaded`, the epilogue), or before
# it, making the C the first pops add to (`stored`, the prologue).
_Walk = namedtuple("_Walk", "nest loaded inputs body stored d invariant width walk "
                            "coords n_axis prelude reduce outputs")

# The running reduction of an epilogue's innermost loop: the value it carries, what each trip
# combines into it, its seed, the loop's result, and the ops after the loop that make the row's
# answer of that result and store it.
_Reduction = namedtuple("_Reduction", "carried combined init result post")


_LOADS = ("affine.vector_load", "vector.load")


_STORES = ("affine.vector_store", "vector.store")


_SPLATS = ("vector.broadcast", "vector.splat")


_MAX_POINTS = 1 << 16


class _KeptApart(Exception):
    """Why a loop beside a dot stays a loop; stamped on it as KEPT_APART."""


# Ops whose element i the pops make, at their own width, as the walk makes it at its own: from the
# operands' element i, from i itself (vector.step), or the lane's index (pytorchsim.lane_id).
_ALIGNED = _SPLATS + ("vector.step", "pytorchsim.lane_id")


# The combining ops whose answer does not depend on the order they take the terms in: the pops
# reach a row's elements in another order, and fewer at a time, than the walk.
_ORDERLESS = tuple(k for k in REDUCE_KIND if k not in ("arith.addf", "arith.mulf"))


# The _ORDERLESS ops whose answer changes with how many times a term is folded, by their identity:
# a row's seed is folded once a lane, so at the pops' width as many times as it has lanes there.
_COUNTED = {"arith.addi": 0, "arith.muli": 1, "arith.xori": 0}


def _is_aligned(o):
    return is_elementwise(o.name) or o.name in _ALIGNED


def _is_fold(o):
    """An op after a reducing loop that folds what it carried into its row's answer: a vector.reduction of one
    vector that tpu-lower-reduction folds by one RVV instruction (a pytorchsim.reduction, or a kind with none, is
    a halving tree the pops cannot make)."""
    from .lower_reduction import lane_reduction_kind
    return (o.name == "vector.reduction" and len(o.operands) == 1 and _one_vector(o.operands[0].type)
            and lane_reduction_kind(o) is not None)


def find_epilogue(op, g, c, ip):
    """The first loop after `op`, past nothing but ops of no effect that make values from values
    (elementwise, _ALIGNED), when it reads C's elements only to write each, through elementwise
    ops (by dialect, is_elementwise: effects_on could say an op has no effect, not that it
    is elementwise), to the same element of one buffer, C or another, or to fold them along each row of C (_Reduction). The
    loops around its innermost may make, a row at a time, what the row's elements take."""
    o = epilogue_loop(op)
    if o is None:
        return None
    try:
        return _match_walk(op, o, g, c, ip)
    except _KeptApart as e:
        if _among(o, _block_users(op.operands[2], o.block)):
            o.attributes[KEPT_APART] = ir.StringAttr.get(f"not run at the pops: {e}")
        return None


def epilogue_loop(op, loads=None):
    """The loop find_epilogue tries to run at `op`'s pops, or None. Given a list `loads`, a whole-tile load of a buffer
    `op` does not touch (whole_tile_load), or a view of one, does not end the walk to it: it is added to `loads`."""
    roots = {buffer_root(v) for v in op.operands}
    ops = [o.operation for o in op.operation.block.operations]
    at = next(i for i, o in enumerate(ops) if o == op.operation)
    for o in ops[at + 1:]:
        if o.name == "affine.for":
            return o
        if loads is not None and (whole_tile_load(o) and buffer_root(o.opview.sram) not in roots
                                  or is_view(o) and buffer_root(o.results[0]) not in roots):
            loads.append(o)
            continue
        if not _makes_values(o):
            return None
    return None


def prologue_loop(op):
    """The loop find_prologue tries to run at `op`'s first pops, or None: the last op before `op` but views and ops of
    no effect that make values from values."""
    ops = [o.operation for o in op.operation.block.operations]
    for o in reversed(ops[:ops.index(op.operation)]):
        if o.name == "affine.for":
            return o
        if not is_view(o) and not _makes_values(o):
            return None
    return None


def _makes_values(o):
    """Whether `o` is an op of no effect that makes values from values (elementwise, _ALIGNED)."""
    return (not len(o.regions) and len(o.results) > 0 and _is_aligned(o)
            and not any(isinstance(v.type, ir.MemRefType) for v in list(o.operands) + list(o.results)))


def find_prologue(op, g, c, ip):
    """prologue_loop's loop when all it does is to store in each element of C, through elementwise ops, what it makes
    of the same element of C or of other buffers, as find_epilogue reads them: the pops that start an element's sum
    then add to it as it is made. None for any other."""
    o = prologue_loop(op)
    if o is None:
        return None
    try:
        return _match_walk(op, o, g, c, ip, before=True)
    except _KeptApart:
        return None


def whole_tile_load(o):
    """Whether `o` is a load the descriptor moves as one tile: no index, cut, subtile or run-time stride."""
    if o.name != TransferOp.OPERATION_NAME or not is_load(o):
        return False
    tx = o.opview
    return not (tx.gather_indices is not None or len(tx.dyn_strides) or tx.dyn_offset_stride is not None
                or tx.dyn_pad is not None or any(a in o.attributes for a in ("chunk_sizes", "delinearize", "gather_dim")))


def runs_at_pops(op, g, vec):
    """The loop find_epilogue would run at `op`'s pops of `g`, each a `vec`, or None; nothing is built
    or stamped."""
    o = epilogue_loop(op)
    if o is None:
        return None
    try:
        _match_walk(op, o, g, GemmOperand(None, vec, None), None)
    except _KeptApart:
        return None
    return o


def widest_element_bits(loop):
    """The widest element, in bits, of a vector `loop` makes or takes (an index is 64): what a pop
    of the elements the loop runs at it holds at the most, in the epilogue's widest type."""
    from mlir.ir import IndexType
    from ....support.ir_utils import elem_bits, walk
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
    from ....support.register_groups import registers_live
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


def _match_walk(op, loop, g, c, ip, before=False):
    """find_epilogue's loop, or with `before` find_prologue's, as a _Walk, or _KeptApart saying why it stays a loop."""
    from ....support.indexing_maps import MATMUL_N, matmul_axis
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
    if before and (prelude or reduce is not None):
        raise _KeptApart("its rows make more than C's elements")
    of_c = [x for x in (stores if before else loads) if _access_buffer(x) == C]
    if len(of_c) != 1 or not _one_vector(_accessed(of_c[0]).type):
        raise _KeptApart(f"it does not {'store' if before else 'read'} C once, a 1-D vector at a time")
    width_cons = ir.VectorType(_accessed(of_c[0]).type).shape[0]
    access = _access(of_c[0])
    D, stored = (_access_buffer(stores[0]), stores[0].operands[0]) if stores else (None, None)
    if stores and (_access(stores[0]) != access or not _one_vector(stored.type)
                   or ir.VectorType(stored.type).shape[0] != width_cons):
        raise _KeptApart("it does not store the element it reads of C")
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
    row_loads, row_stores = ([o for o in prelude if o.name in _LOADS],
                             [o for o in post if o.name in _STORES])
    for o in prelude + post:
        if o.name in _LOADS + _STORES:
            if (o.name in _STORES) == _among(o, prelude):
                raise _KeptApart(f"a row of it runs {o.name} where it cannot")
        elif o.regions or not (_is_aligned(o) or (_is_fold(o) and _among(o, post))):
            raise _KeptApart(f"a row of it runs {o.name}, not an elementwise op")
    if reduce is not None and not row_stores:
        raise _KeptApart("what its rows fold is stored nowhere")
    outs = ([D] if D is not None else []) + [_access_buffer(x) for x in row_stores]
    ins = [_access_buffer(x) for x in loads if _access_buffer(x) != C]
    # An input the loop stores back to, element by element, is read at the pop that writes it. C may be that input:
    # the pop that ends an element's sum then stores what the loop makes of it in the sum's place.
    others = [x for x in outs if x != C or D is None or x != D]
    inputs = [x for x in ins if D is None or x != D] + [_access_buffer(x) for x in row_loads]
    buffers = [C] + others + inputs
    if len({buffer_root(x) for x in buffers}) != len(buffers):
        raise _KeptApart("two of C, its outputs and its other inputs are one buffer")
    if not before:              # prologue_loop goes past nothing that reads or writes a buffer
        _refuse_overlap(op, loop, others, inputs)
    if D is not None and D != C and not _banked_alike(D, C):
        raise _KeptApart("a buffer it touches is not banked as C is")
    # An input is read where C is, or all rows of C read one run of it (_row_start), at C's column.
    starts = {}
    for x in loads:
        if not _one_vector(x.results[0].type) or ir.VectorType(x.results[0].type).shape[0] != width_cons:
            raise _KeptApart("a load does not read the element its store writes")
        buf = _access_buffer(x)
        if _access(x) == access and (buf == C or _banked_alike(buf, C)):
            continue
        starts[x.results[0]] = None if buf == D else _row_start(x, coords, 1 - n_axis)
        if starts[x.results[0]] is None:
            raise _KeptApart("a buffer it touches is not banked as C is" if _access(x) == access else
                             "a load does not read the element its store writes")
    width = ir.VectorType(c.vec).shape[0]
    if reduce is not None and width != width_cons:
        comb = producer(reduce.combined).name
        if comb in _COUNTED and not _splat_is(reduce.init, _COUNTED[comb]):
            raise _KeptApart(f"its {comb} fold's seed is not the identity, which a row folds once "
                             f"a lane: {width} times at the pops, {width_cons} in the walk")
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
    if before and n_axis in coords.values():
        raise _KeptApart("it takes the index of a row, which the first pops are not given")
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
    pops = [n * M + m * rows + i for n in range(gr[0]) for m in range(gr[2])
            for i in range(0, g.rows, g.words)]
    if runs_of(cons, width_cons) is None or runs_of(cons, width_cons) != runs_of(pops, width):
        raise _KeptApart("the elements of C it walks are not the ones the pops write")
    if ip is None:
        return None
    invariant = {}
    with ip:
        for v in outside + ([reduce.init] if reduce is not None else []):
            _invariant(v, op.operation, width_cons, width, invariant)
        inputs = []
        for x in loads:
            buf = _access_buffer(x)
            if x == of_c[0]:
                continue
            elt = ir.MemRefType(buf.type).element_type
            inputs.append((x.results[0], c if buf == C else
                           GemmOperand(bank_view(buf, SS), ir.VectorType.get([width], elt), zero_of(elt)),
                           starts.get(x.results[0])))
        d = None if D is None else GemmOperand(
            bank_view(D, SS), ir.VectorType.get([width], ir.MemRefType(D.type).element_type), None)
    return _Walk(loop, None if before else _accessed(of_c[0]), inputs, body, stored, d, invariant,
                 width, width_cons, coords, n_axis, prelude, reduce, outs)


def _is_identity(m):
    """Is the affine map (None: no map) one that takes each index as its own?"""
    return m is None or (m.n_symbols == 0 and len(m.results) == m.n_dims and all(
        isinstance(e, ir.AffineDimExpr) and e.position == k for k, e in enumerate(m.results)))


def _row_start(o, coords, axis):
    """Where in its bank the load `o` reads element 0 along C's `axis`, when that axis's counter is the one index it takes
    and a step of it the next element there: every row of C reads the same run. None for any other load."""
    m, idx = _access(o)
    at = list(idx) if m is None else [
        idx[e.position] if isinstance(e, ir.AffineDimExpr) else e.value if isinstance(e, ir.AffineConstantExpr) else None
        for e in m.results]
    strides = bank_layout(_access_buffer(o))[0]
    if len(at) != len(strides):
        return None
    start, moving = 0, 0
    for v, stride in zip(at, strides):
        n = v if v is None or isinstance(v, int) else const_int(v)
        if n is not None:
            start += n * stride
        elif stride == 1 and coords.get(v) == axis:
            moving += 1
        else:
            return None
    return start if moving == 1 else None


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
    _is_aligned (a vector constant a splat), a _is_fold of the walk's vector?"""
    vals = list(o.operands) + list(o.results)
    if not any(_wide(v.type, walk) for v in vals):
        return True
    if o.name == "arith.constant":
        return _splat_of(o.results[0]) is not None
    if _is_aligned(o):
        return True
    return _is_fold(o) and _wide(o.operands[0].type, walk)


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


def _accessed(o):
    """The value a vector load makes or a vector store writes."""
    return o.operands[0] if o.name in _STORES else o.results[0]


def _access(o):
    """(map or None, index operands) of a vector load or store."""
    idx = list(o.operands[2:] if o.name in _STORES else o.operands[1:])
    m = ir.AffineMapAttr(o.attributes["map"]).value if "map" in o.attributes else None
    return (m, tuple(idx))


def _one_vector(ty):
    return isinstance(ty, ir.VectorType) and len(ir.VectorType(ty).shape) == 1


def _reshapes_in_lanes(p):
    """Whether view `p` only regroups the axes below the lane one: every element stays where it is in its lane."""
    if p.name not in ("memref.collapse_shape", "memref.expand_shape"):
        return False
    src, dst = ir.MemRefType(p.operands[0].type), ir.MemRefType(p.results[0].type)
    return src.shape[0] == dst.shape[0]


def _banked_alike(x, C):
    """Does element o of `x` sit, in each lane, where element o of C does -- same shape, strides,
    lanes, and neither a view whose own offset would shift it?"""
    if any(is_view(p) and not (is_bank_view(p) or is_retyped_view(p) or _reshapes_in_lanes(p))
           for p in (producer(v) for v in (x, C)) if p is not None):
        return False
    tx, tc = ir.MemRefType(x.type), ir.MemRefType(C.type)
    return (list(tx.shape) == list(tc.shape) and bank_layout(x) == bank_layout(C)
            and lane_size(x) == lane_size(C) and lane_size(C) is not None)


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
    from ....support.ir_utils import const_int
    for iv, x in env:
        if v == iv:
            return x
    return const_int(v)


def unread_stores(op, buf, lo):
    """The nests in the dot `op`'s block that do nothing but one store to `buf`'s buffer, every element of it at `lo`
    or past it in its bank, where `op` reads nothing and no other op reads the buffer at all."""
    users = _users(buf)
    if any(o != op.operation and not writes_through_this_operand(o, _Use(k)) for o, k in users):
        return []
    out = []
    for nest in _block_users(buf, op.operation.block, True):
        inner = _nest(nest)[1] if nest.name == "affine.for" else []
        if len(inner) != 1 or inner[0].name not in _STORES or not _one_vector(inner[0].operands[0].type):
            continue
        loops = _nest(nest)[0]
        bounds = [loop_bounds(lp) for lp in loops]
        if any(b is None or None in b or b[2] <= 0 for b in bounds):
            continue
        strides, offset = bank_layout(_access_buffer(inner[0]))
        try:
            starts = _consumer_starts(_access(inner[0]), bounds,
                                      [lp.regions[0].blocks[0].arguments[0] for lp in loops], strides)
        except _KeptApart:
            continue
        if starts and offset + min(starts) >= lo:
            out.append(nest)
    return out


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
    from ....support.ir_utils import const_index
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


def widened_inputs(epi):
    """The bf16 inputs of `epi`, read where C is, its body only casts to f32: [(the walk's value, its GemmOperand)]."""
    out = []
    for loaded, operand, start in epi.inputs:
        users = [u.owner for u in loaded.uses]
        if (start is None and isinstance(ir.MemRefType(operand.value.type).element_type, ir.BF16Type) and users
                and all(u.name == "arith.extf" and _among(u, epi.body)
                        and isinstance(ir.VectorType(u.results[0].type).element_type, ir.F32Type) for u in users)):
            out.append((loaded, operand))
    return out


def build_epilogue(epi, total, at, row, column, unrounded=False, wide=()):
    """The epilogue on one pop's sum, of `row` (_build_walk at the pop's elements of C), its result written there in its
    own buffer and folded into the row's. `unrounded`: the value its last op, a cast, would store
    is returned and not stored. `wide`: the inputs given as f32, (value, its f32) each, in place of a load
    and the casts of it."""
    vals = dict(row.vals)
    vals[epi.loaded] = total
    if epi.reduce is not None:
        vals[epi.reduce.carried] = row.acc
    for loaded, value in wide:
        vals.update((u.owner.results[0], value) for u in loaded.uses)
    _build_walk(epi, vals, at, column, epi.body[:-1] if unrounded else epi.body, [loaded for loaded, _ in wide])
    if epi.d is not None and not unrounded:
        transfer_write(vals[epi.stored], epi.d.value, at, True)
    if epi.reduce is not None:
        row.acc = vals[epi.reduce.combined]
    return vals[epi.body[-1].operands[0]] if unrounded else None


def build_prologue(pro, at, column):
    """What the prologue makes of the elements of C at `at`, for a pop to add to (_build_walk)."""
    vals = dict(pro.invariant)
    _build_walk(pro, vals, at, column, pro.body)
    return vals[pro.stored]


def _build_walk(walk, vals, at, column, body, given=()):
    """`body` of `walk` at the pop whose elements of C sit at `at`, what it makes entered in `vals`: its inputs but the
    `given` read there, or at the pop's column of the row all rows read (_row_start), its ops retyped to the pop's width.
    `column()` is the index along M of the pop's first element, for an op that takes it."""
    from mlir.dialects import arith
    from ....support.ir_utils import const_index
    for iv, d in walk.coords.items():
        if d != walk.n_axis:
            vals[iv] = column()
            break
    for loaded, operand, start in walk.inputs:
        if loaded not in given:
            where = at if start is None else [const_index(0), arith.AddIOp(column(), const_index(start)).result]
            vals[loaded] = transfer_read(operand.vec, operand.value, where, operand.pad, True)
    for o in body:
        if not (len(o.results) and o.results[0] in vals):
            _clone(o, vals, walk.walk, walk.width)


def data_reach(op, buf, axis, known):
    """How far the data of `buf` reaches along its `axis` when `op` runs, or None for all of it:
    its last writer in the block is a load of the whole tile, `buf` itself, that bounds the axis
    and fills what is past the bounds with zeros -- the high end of that bounds."""
    w = last_writer(op.operation, buf)
    if w is None or w.name != TransferOp.OPERATION_NAME or not is_load(w):
        return None
    tx = w.opview
    if (tx.gather_indices is not None or tx.dyn_pad is not None or tx.bounded_dims is None
            or tx.pad is None or ir.IntegerAttr(tx.pad).value != 0
            or tx.sram.type != buf.type or interval(tx.sram_offset, known) != (0, 0)):
        return None
    if tx.chunk_sizes is not None and \
            list(int_array(tx.chunk_sizes)) != list(ir.MemRefType(buf.type).shape):
        return None
    axes = list(int_array(tx.bounded_dims))
    if axis not in axes:
        return None
    high = interval(list(tx.bounds)[2 * axes.index(axis) + 1], known)
    return None if high is None else high[1]


_NEST_OPS = ("affine.for", "affine.yield", "affine.apply", "scf.for", "scf.yield",
             "vector.broadcast", "vector.splat")


def _carried_to(load, buf, op):
    """The buffer an elementwise loop nest moves `buf` to, column for column, or None: `load`
    reads `buf` in a nest of loops that holds nothing but loads, arithmetic and stores, the dot
    `op` is not in it, and every store is to one other buffer at the indices a load of `buf` has.
    What is past a column of `buf` is then past the same column of that buffer, and nowhere else."""
    from ....support.ir_utils import walk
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
        elif x.name not in _NEST_OPS and not is_elementwise(x.name):
            return None
    if not stores:
        return None
    to = stores[0].operands[1]
    for x in stores:
        if buffer_root(x.operands[1]) != buffer_root(to) or buffer_root(to) == buffer_root(buf) \
                or _access(x) not in reads:
            return None
    return to


def read_only_within(op, buf, axis, columns, known, depth=0):
    """Whether nothing reads `buf` past its first `columns` along `axis` but what cannot tell:
    every user is the dot `op`, a write, a store to memory that bounds the axis within the
    columns, or a loop that moves the buffer element for element to another of which the same
    holds (_carried_to: the same indices, so the same axis)."""
    for o, k in _users(buf):
        if o == op.operation or writes_through_this_operand(o, _Use(k)):
            continue
        if o.name == TransferOp.OPERATION_NAME and not is_load(o):
            tx = o.opview
            axes = [] if tx.bounded_dims is None else list(int_array(tx.bounded_dims))
            high = (interval(list(tx.bounds)[2 * axes.index(axis) + 1], known) if axis in axes
                    else None)
            if high is None or high[1] > columns:
                return False
            continue
        to = _carried_to(o, buf, op)
        if (to is None or depth > 2 or ir.MemRefType(to.type).rank != ir.MemRefType(buf.type).rank
                or not read_only_within(op, to, axis, columns, known, depth + 1)):
            return False
    return True
