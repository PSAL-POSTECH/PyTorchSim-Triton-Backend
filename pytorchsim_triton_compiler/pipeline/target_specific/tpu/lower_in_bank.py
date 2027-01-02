"""lower_in_bank: a `pytorchsim.convert_layout` whose elements every lane has, each in its own bank or a source every
bank holds, as each lane's copy -- the readers take the rows straight from the source in registers, or each lane copies
them into the destination; no lane sends anything (lower_convert_layout tries it before the XLU)."""

import itertools

import mlir.ir as ir  # noqa: E402

from ....support.bank_layout import bank_layout, is_uniform
from ....support.buffer_users import buffer_root, buffer_users
from ....support.layout_convert import fold_onto_lanes, held_by, in_bank_rows, kind_of, pairs_of, rows_written
from ....support.ir_utils import name_of, op_of, places_in_walk, within


def lower_in_bank(op, lanes, vector_bits):
    """`op` lowered as each bank's copy from its own store, when its source is UNIFORM or no element
    changes its lane and every destination row takes one source row in every bank that holds it
    (in_bank_rows): True, the op gone; else False, nothing built. No vector it builds is over
    `vector_bits`, a register group."""
    src, dst = op.operands[0], op.operands[1]
    shapes = list(src.type.shape), list(dst.type.shape)
    pairs = pairs_of(op, kind_of(op), lanes)
    if not is_uniform(src):
        s_lane, _, d_lane, _ = fold_onto_lanes(pairs, *shapes, lanes).cols
        if (s_lane != d_lane).any():
            return False
    rows = in_bank_rows(pairs, held_by(dst, lanes), *shapes, lanes)
    if rows is None:
        return False
    why = _build_register_reads(op, src, dst, rows, lanes)
    if why is not None and not _forward_the_source(op, src, dst, rows, lanes):
        _build_in_lane_spread(op, src, dst, rows, lanes, vector_bits, why)
    op.operation.erase()
    return True


_READS = ("affine.vector_load", "vector.transfer_read")


SPREAD_WHY = "pytorchsim.spread_because"


def _build_register_reads(op, src, dst, rows, lanes):
    """A broadcast of what every lane holds, read by vector loads that each take the same source
    rows at every iteration, needs no destination: each load becomes those rows read once from the
    source before the copy and repeated in the vector register, the layout the load walks (the v6e
    uses a lane fold's pop in place). None when built; else why not, building nothing: every load
    the copy's result reaches must be one."""
    from ....support.bank_layout import bank_view
    from mlir.ir import InsertionPoint
    loads = _get_loads_of_this_copy(op, dst, rows, lanes)
    if isinstance(loads, str):
        return loads
    plans = []
    for ld in loads:
        seq = _get_rows_every_iteration(ld, rows)
        if isinstance(seq, str):
            return seq
        period = _get_period(seq)
        if period is None:
            return f"a load takes rows that repeat no run of a step of one: {name_of(ld)}"
        plans.append((ld, seq[0], period, len(seq)))
    made = {}
    with InsertionPoint(op):
        s_bank = bank_view(src, lanes)
        for ld, first, period, n in plans:
            if (first, period, n) not in made:
                made[(first, period, n)] = _build_repeated_rows(s_bank, first, period, n)
            ld.results[0].replace_all_uses_with(made[(first, period, n)])
            ld.operation.erase()
    return None


def _forward_the_source(op, src, dst, rows, lanes):
    """A copy of every row of a buffer to the same row of another is no copy where nothing writes either after it: the
    loads of its destination, all it has, read its source instead. True when so."""
    from mlir.ir import InsertionPoint, Operation
    from ....dialect.pytorchsim import BankViewOp, view_root
    from ....support.bank_layout import bank_offset, get_rows_per_lane
    from ....support.ir_utils import producer
    held, copy = view_root(src), view_root(dst)

    def users(buffer):
        return list(dict.fromkeys(op_of(u.op).operation for u in buffer_users(buffer)))
    allocs = [producer(held), producer(copy)]
    depth = get_rows_per_lane(copy, lanes)
    if any(name_of(a) != "memref.alloc" for a in allocs) or allocs[0].block != allocs[1].block \
            or bank_offset(src) or bank_offset(dst) \
            or get_rows_per_lane(held, lanes) != depth or rows != {r: r for r in range(depth)}:
        return False
    loads = _get_loads_of_this_copy(op, dst, rows, lanes)
    before = [_get_ancestor_in(o, op.operation.block) for o in users(held) if o != op.operation]
    if isinstance(loads, str) or len(loads) + 1 != len(users(copy)) or any(
            o is None or not o.is_before_in_block(op.operation) for o in before):
        return False
    if allocs[1].is_before_in_block(allocs[0]):
        allocs[0].move_before(allocs[1])
    with InsertionPoint.after(allocs[0]):
        view = Operation.create(BankViewOp.OPERATION_NAME, results=[copy.type], operands=[held]).results[0]
    copy.replace_all_uses_with(view)
    allocs[1].erase()
    return True


def _get_loads_of_this_copy(op, dst, rows, lanes):
    """The vector loads that take what `op` writes into `dst`'s buffer, the offsets of a bank in `rows`: every read
    behind `op` of an offset no op has written since. Why not, when one is no vector load, stands outside `op`'s block
    or also takes, or may take, what was written since, when the buffer is read before `op` inside a loop around `op`,
    or when an op in a loop or a branch that `op` is not in writes the buffer while it still holds rows of `op`: a read
    ahead of it may take what it wrote a trip ago, and one behind it what `op` wrote."""
    users, loops = buffer_users(dst), _get_enclosing_loops(op.operation)
    at, *places = places_in_walk([op.operation] + [u.op.operation for u in users])
    left, unknown, out = set(rows), None, []
    for k, o, reads, writes in sorted(((k, u.op, u.reads, u.writes) for k, u in zip(places, users)),
                                      key=lambda user: user[0]):
        if k < at and reads and any(within(o.operation.parent, lp) for lp in loops):
            return f"the result is read before the copy in a loop around it: {name_of(o)}"
        if k <= at or not left:
            continue
        touched = _get_offsets(o, op.operation, dst, lanes)
        if reads and name_of(o) not in _READS:
            return f"the result is read by other than a vector load: {name_of(o)}"
        if reads and (touched is None or touched & left):
            if _get_ancestor_in(o, op.operation.block) is None:
                return f"the result is read outside the copy's block: {name_of(o)}"
            if len(left) < len(rows) and (touched is None or not touched <= left):
                return f"the result is read with what is written over it since: {name_of(o)}"
            if unknown is not None:
                return f"the result is read behind a write at offsets not known here: {name_of(unknown)}"
            out.append(o)
        if writes:
            if _is_run_apart(o, op.operation):
                return f"the result is written again in a loop or a branch: {name_of(o)}"
            unknown = o if touched is None else unknown
            left -= touched or set()
    return out or "nothing reads the result"


def _get_offsets(o, op, dst, lanes):
    """The offsets of a bank of `dst`'s buffer the vector load or store `o` takes, or the copy `o` into it writes in
    every lane; None for another op, and where they cannot be listed."""
    from .mxu import get_bank_offsets
    if name_of(o) != name_of(op):
        return get_bank_offsets(o, op, dst)
    into = o.operands[1]
    if buffer_root(into) != buffer_root(dst) or bank_layout(into) != bank_layout(dst) \
            or into.type.element_type != dst.type.element_type:
        return None
    return rows_written(o, lanes)


def _get_enclosing_loops(o):
    out, p = [], o.parent
    while p is not None and name_of(p) != "func.func":
        if name_of(p) in ("affine.for", "scf.for", "scf.while", "affine.parallel", "scf.parallel"):
            out.append(p)
        p = p.parent
    return out


def _is_run_apart(o, op):
    """Whether `o` stands in a loop or a branch in a region that `op` is not in, and so may run more often than `op` or
    not at all. An affine.for is one pass over a tile, which always runs."""
    around = [op]
    while name_of(around[-1].parent) != "func.func":
        around.append(around[-1].parent)
    while not any(o.block == a.block for a in around):
        o = o.parent
        if name_of(o).startswith("scf."):
            return True
    return False


def _get_ancestor_in(o, block):
    """`o` or the op around it that stands in `block`."""
    while o is not None and o.block != block:
        if name_of(o) == "func.func":
            return None
        o = o.parent
    return o


def _get_rows_every_iteration(ld, rows):
    """The source rows a 1-D vector load takes, when they are the same at every iteration of the
    loops around it; else why not."""
    from mlir.ir import AffineMapAttr, BlockArgument, VectorType
    from ....support.ir_utils import const_int, eval_affine, loop_bounds
    vt = VectorType(ld.results[0].type)
    if len(vt.shape) != 1:
        return f"a load of more than one dim: {name_of(ld)}"
    mem = ld.operands[0]
    if name_of(ld) == "affine.vector_load":
        amap, idx = AffineMapAttr(ld.attributes["map"]).value, list(ld.operands[1:])
    else:
        from mlir.ir import AffineMap, ArrayAttr, BoolAttr, MemRefType
        rank = len(MemRefType(mem.type).shape)
        if AffineMapAttr(ld.attributes["permutation_map"]).value != \
                AffineMap.get_minor_identity(rank, 1) or \
                not all(BoolAttr(b).value for b in ArrayAttr(ld.attributes["in_bounds"])) or \
                len(ld.operands) != rank + 2:
            return f"a transfer that is not a 1-D, in-bounds, unmasked read: {name_of(ld)}"
        amap, idx = None, list(ld.operands[1:1 + rank])
    strides, base = bank_layout(mem)
    ivs, ranges, which = [], [], []
    for v in idx:
        if const_int(v) is not None:
            which.append(None)
            continue
        if v not in ivs:
            loop = op_of(v.owner.owner) if isinstance(v, BlockArgument) else None
            b = loop_bounds(loop) if loop is not None else None
            if b is None or None in b or list(loop.regions[0].blocks[0].arguments)[0] != v:
                return ("an index that is neither a constant nor a counter of constant "
                        f"bounds: {name_of(ld)}")
            ivs.append(v)
            ranges.append(range(*b))
        which.append(ivs.index(v))
    seq = None
    for point in itertools.product(*ranges):
        vals = [const_int(v) if w is None else point[w] for v, w in zip(idx, which)]
        if amap is not None:
            n = amap.n_dims
            vals = [eval_affine(e, vals[:n], vals[n:]) for e in amap.results]
        start = base + sum(a * s for a, s in zip(vals, strides))
        got = [rows.get(start + k) for k in range(vt.shape[0])]
        if None in got:
            return f"a load reads rows the copy does not write: {name_of(ld)}"
        if seq is not None and got != seq:
            return f"a load takes other rows at another iteration: {name_of(ld)}"
        seq = got
    return seq


def _get_period(seq):
    """The shortest run `seq` repeats, when that run is one row or rows at a step of one."""
    n = len(seq)
    for p in range(1, n + 1):
        if n % p or any(seq[k] != seq[k % p] for k in range(n)):
            continue
        run = seq[:p]
        return p if all(run[k + 1] == run[k] + 1 for k in range(p - 1)) else None
    return None


def _build_repeated_rows(s_bank, first, period, n):
    """A vector of `n` that is the `period` source rows from `first`, repeated: one row broadcast in
    the vector register it is read into, a run read once and joined with itself."""
    from ....support.ir_utils import const_index, transfer_read, zero_of
    from mlir.dialects import vector
    from mlir.ir import MemRefType, VectorType
    elt = MemRefType(s_bank.type).element_type
    v = transfer_read(VectorType.get([period], elt), s_bank, [const_index(0), const_index(first)],
                      zero_of(elt), True)
    if period == 1:
        return vector.BroadcastOp(VectorType.get([n], elt), v).result if n > 1 else v
    if n == period:
        return v
    return vector.ShuffleOp(v, v, [k % period for k in range(n)]).result


def _build_in_lane_spread(op, src, dst, rows, lanes, vector_bits, why):
    """Each lane copies its own bank's rows into the destination's, a block (_blocks_of) at a time and a register group
    at most: one row repeated is broadcast in the register it is read into, and a few runs of rows taken by turns, or
    one dealt to a few, are joined or parted in registers, as the v6e packs them, and more are transposed in them.
    Each write carries SPREAD_WHY, why the readers do not hold the rows in registers instead."""
    from mlir.ir import InsertionPoint, MemRefType, StringAttr, VectorType
    from ....support.bank_layout import bank_view
    from ....support.ir_utils import zero_of
    from .xlu import read_rows, register_bits, write_rows
    elt = MemRefType(src.type).element_type
    longest = vector_bits // register_bits(elt)
    joined = [n for n in (2, 4, 8) if n * register_bits(elt) <= 64]
    with InsertionPoint(op):
        s_bank, d_bank = bank_view(src, lanes), bank_view(dst, lanes)

        def read(at, step, n):
            return read_rows(s_bank, at, step, VectorType.get([n], elt), zero_of(elt))

        def write(v, at, step=1):
            write_rows(v, d_bank, at, step).attributes[SPREAD_WHY] = StringAttr.get(why)

        for to, at, turns, step, runs in _blocks_of(rows):
            if runs == 1:
                for k, n in _parts_of(turns, longest):
                    write(read(at + k * step, step if n > 1 else 1, n), to + k)
            elif turns in joined:
                for q, n in _parts_of(runs, longest // turns):
                    write(_join([read(at + k * step + q, 1, n) for k in range(turns)]), to + q * turns)
            elif runs == step and runs in joined:
                for k, n in _parts_of(turns, longest // runs):
                    whole = read(at + k * step, 1, n * runs)
                    for q in range(runs):
                        write(_shuffle(whole, whole, range(q, n * runs, runs)), to + q * turns + k)
            else:
                for (q, columns), (k, held) in itertools.product(_parts_of(runs, longest), _parts_of(turns, longest)):
                    turned = _transpose([read(at + (k + j) * step + q, 1, columns) for j in range(held)], longest)
                    for j in range(columns):
                        write(turned(j), to + (q + j) * turns + k)


def _blocks_of(rows):
    """{destination row: source row} as blocks (destination row, source row, `turns`, `step`, `runs`), in order: the
    destination's rows, one after another, take a row of each of `turns` runs in turn, which start `step` rows apart
    and are `runs` rows long; one run of rows `step` apart where `runs` is 1."""
    out, left = [], sorted(rows, reverse=True)
    while left:
        to = left[-1]
        at, turns, runs = rows[to], 1, 1
        step = rows.get(to + 1, at + 1) - at
        while rows.get(to + turns) == at + turns * step:
            turns += 1
        while step not in (0, 1) and all(
                rows.get(to + runs * turns + k) == at + k * step + runs for k in range(turns)):
            runs += 1
        out.append((to, at, turns, step, runs))
        del left[-turns * runs:]
    return out


def _parts_of(n, longest):
    """(first, how many) of the parts of `n` things, each of `longest` but the last."""
    return [(k, min(longest, n - k)) for k in range(0, n, longest)]


def _join(vectors):
    """The vectors' elements by turns: the first of each, then the second of each; a power of two of them."""
    if len(vectors) == 1:
        return vectors[0]
    even, odd = _join(vectors[::2]), _join(vectors[1::2])
    n = even.type.shape[0]
    return _shuffle(even, odd, [k for pair in zip(range(n), range(n, 2 * n)) for k in pair])


def _transpose(rows, width):
    """The columns of the vectors `rows`, `width` or fewer of as many elements: a function of a column's number. Two
    registers trade their odd elements for the even, then their odd pairs, up to the rows' count: a slide each."""
    count, held = ir.VectorType(rows[0].type).shape[0], 1 << (len(rows) - 1).bit_length()
    regs = [_shuffle(v, v, [k if k < count else -1 for k in range(width)]) if count < width else v for v in rows]
    regs += regs[-1:] * (held - len(rows))
    apart = 1
    while apart < held:
        for i in (i for i in range(held) if not i & apart):
            a, b = regs[i], regs[i + apart]
            regs[i] = _shuffle(a, b, [width + k - apart if k & apart else k for k in range(width)])
            regs[i + apart] = _shuffle(a, b, [width + k if k & apart else k + apart for k in range(width)])
        apart *= 2

    def column(j):
        v, first = regs[j % held], j // held * held
        return v if len(rows) == width else _shuffle(v, v, range(first, first + len(rows)))
    return column


def _shuffle(a, b, picks):
    from mlir.dialects import vector
    return vector.ShuffleOp(a, b, list(picks)).result
