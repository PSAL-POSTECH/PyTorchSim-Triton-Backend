"""What an integer of the kernel can be: `interval` of bounds or an index, given that each program
id is below its axis of the launch grid (`program_ids`). Shared by every pass that asks how far a
masked tile reaches (pytorchsim-eliminate-unread-padding, the matrix unit's lowering)."""

import math
import operator

from mlir.dialects import arith

from ..dialect.pytorchsim import native
from .ir_utils import add_linear, const_int, linear, op_of, producer

_CASTS = (arith.IndexCastOp, arith.IndexCastUIOp, arith.ExtSIOp, arith.ExtUIOp)


def interval(v, known):
    """(low, high), inclusive, of the integer `v`, or None: constants, the values `known` (known_of's) maps to theirs
    (the program ids, each within its axis of the launch grid), and what arith's add, sub, mul,
    min, max, and div and rem of non-negatives by positives make of them. An over-estimate: the
    two sides of an op are taken apart, so `x - x` is not 0."""
    return native().interval(v, known)


def highest(form, known):
    """The most `form`, one of ir_utils.linear's, can be, or None. A min, max or select among its leaves is taken with
    the rest of the form added to each side, so what a bound takes off its start cancels, one made from another leaf
    before that leaf; every other leaf by interval()."""
    made = {v: op.opview for v, op in ((v, producer(v)) for v in form[0]) if op is not None}
    choices = [v for v, op in made.items() if isinstance(op, (arith.MinSIOp, arith.MaxSIOp, arith.SelectOp))]
    if not choices:
        ranges = {v: interval(v, known) for v in form[0]}
        return None if None in ranges.values() else form[1] + sum(k * ranges[v][k > 0] for v, k in form[0].items())
    heights = {}
    v = max(choices, key=lambda x: _height(x, heights))
    k, rest = form[0][v], ({x: n for x, n in form[0].items() if x != v}, form[1])
    sides = [highest(add_linear(rest, linear(x, {}, casts=True), k), known) for x in list(made[v].operands)[-2:]]
    if isinstance(made[v], arith.MinSIOp if k > 0 else arith.MaxSIOp):
        return min((x for x in sides if x is not None), default=None)
    return None if None in sides else max(sides)


def lowest(form, known):
    """The least `form` can be, or None: what highest() says of it with its sign turned."""
    most = highest(add_linear(({}, 0), form, -1), known)
    return None if most is None else -most


def _height(v, heights):
    """The most ops on a way from `v` back through what makes it: more than that of any value it is made from."""
    if v not in heights:
        op = producer(v)
        heights[v] = 0 if op is None else 1 + max((_height(x, heights) for x in op.operands), default=0)
    return heights[v]


def known_of(ranges, known=None):
    """What interval() is told: `ranges`, {value: (low, high)}, over what `known` said before."""
    got = native().Known() if known is None else known.copy()
    for v, bounds in ranges.items():
        got[v] = bounds
    return got


def program_ids(op, grid):
    """What is known of the kernel's program ids, for interval(): each pytorchsim.program_id of `op`'s
    function is below its axis of `grid` (grid_bound's answer; an axis it leaves None is unknown);
    with no grid said, nothing is known of them."""
    from mlir.dialects import func as func_d
    from ..dialect.pytorchsim import ProgramIdOp, ops_named
    fn = getattr(op, "operation", op)
    while not isinstance(fn.opview, func_d.FuncOp):
        fn = op_of(fn.parent)
    if not grid:
        return known_of({})
    g = (list(grid) + [1, 1, 1])[:3]
    return known_of({o.results[0]: (0, max(1, int(g[o.opview.axis.value])) - 1)
                     for o in ops_named(fn, ProgramIdOp.OPERATION_NAME) if g[o.opview.axis.value] is not None})


def values_of(v, known, most=4096):
    """The integers `v` takes while the values `known` holds move in their ranges: the one a linear form of it keeps,
    else those of the cases_of it; None where they are None."""
    form = linear(v, {}, casts=True)
    least = lowest(form, known)
    if least is not None and least == highest(form, known):
        return {least}
    cases = cases_of([v], known, most)
    return None if cases is None else {x for x, in cases}


def cases_of(values, known, most=4096):
    """What the integers `values` are together, a set of tuples, over every value of the loop variables of constant
    bounds and of the program ids `known` (program_ids') that arith's add, sub, mul, min, max, select, compare, and div
    and rem of non-negatives make them of, a product by 0 whatever the other factor; None where another op does, or for
    more than `most` cases."""
    import itertools
    free, order, seen = {}, [], set()

    def visit(x):
        if x in seen or const_int(x) is not None:
            return True
        seen.add(x)
        o, got = producer(x), trips_of(x)
        if o is not None and o.name == "pytorchsim.program_id" and interval(x, known) is not None:
            got = range(interval(x, known)[0], interval(x, known)[1] + 1)
        if o is not None and o.name == "arith.muli" and any(interval(a, known) == (0, 0) for a in o.operands):
            got = (0,)
        if got is not None:
            free[x] = got
            return True
        if o is None or not (isinstance(o.opview, _CASTS) or o.name in _CONCRETE) or not all(map(visit, o.operands)) \
                or o.name == "arith.cmpi" and str(o.operands[0].type) == "i1":
            return False
        order.append((x, o))
        return True

    if not all(map(visit, values)) or math.prod(map(len, free.values())) > most:
        return None
    out = set()
    for case in itertools.product(*free.values()):
        at = dict(zip(free, case))
        get = lambda x: at[x] if x in at else const_int(x)
        for x, o in order:
            args = [get(a) for a in o.operands]
            if o.name.startswith(("arith.div", "arith.rem")) and (args[0] < 0 or args[1] <= 0):
                return None
            if isinstance(o.opview, arith.CmpIOp):
                predicate = o.attributes["predicate"].value
                if predicate > 5 and min(args) < 0:
                    return None
                at[x] = int(_COMPARED[predicate if predicate < 6 else predicate - 4](*args))
            else:
                at[x] = args[0] if isinstance(o.opview, _CASTS) else _CONCRETE[o.name](*args)
        out.add(tuple(map(get, values)))
    return out


def affine_of(v, known):
    """The integer `v` as ({leaf: coefficient}, constant), a form as ir_utils.linear's, over the loop variables and
    program ids it is made of, where it is one in every case of cases_of, whatever divisions make it; else None."""
    leaves, todo = {}, [v]
    while todo:
        x = todo.pop()
        o = producer(x)
        if o is None or o.name == "pytorchsim.program_id":
            leaves[x] = None
        else:
            todo += o.operands
    cases = cases_of([v, *leaves], known)
    if not cases:
        return None
    first, terms = min(cases, key=lambda c: c[1:]), {}
    for k, leaf in enumerate(leaves, 1):
        along = [c for c in cases if c[k] != first[k] and c[1:k] + c[k + 1:] == first[1:k] + first[k + 1:]]
        if along:
            terms[leaf] = (along[0][0] - first[0]) // (along[0][k] - first[k])
    constant = first[0] - sum(n * first[k] for k, n in enumerate(map(lambda x: terms.get(x, 0), leaves), 1))
    whole = all(c[0] == constant + sum(terms.get(x, 0) * c[k] for k, x in enumerate(leaves, 1)) for c in cases)
    return ({x: n for x, n in terms.items() if n}, constant) if whole else None


_CONCRETE = {"arith.addi": operator.add, "arith.subi": operator.sub, "arith.muli": operator.mul, "arith.minsi": min,
             "arith.maxsi": max, "arith.divsi": operator.floordiv, "arith.divui": operator.floordiv,
             "arith.remsi": operator.mod, "arith.remui": operator.mod, "arith.ceildivsi": lambda a, b: -(-a // b),
             "arith.cmpi": None, "arith.select": lambda c, a, b: a if c else b}
_COMPARED = (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge)


def trips_of(v):
    """The values of `v`, the variable of an scf.for of constant bounds; None for any other value."""
    from mlir.ir import BlockArgument
    if not isinstance(v, BlockArgument) or v.arg_number != 0 or op_of(v.owner.owner).name != "scf.for":
        return None
    bounds = [const_int(x) for x in op_of(v.owner.owner).operands[:3]]
    return None if None in bounds else range(*bounds)


def fold_lone_program_ids(module, grid):
    """Each pytorchsim.program_id of an axis of `grid` (grid_bound's answer) with one program made its one value, 0."""
    from mlir.ir import InsertionPoint, IntegerAttr
    from ..dialect.pytorchsim import ProgramIdOp, ops_named
    from .ir_utils import funcs
    for op in [o for func in funcs(module) for o in ops_named(func, ProgramIdOp.OPERATION_NAME)]:
        pid = op.results[0]
        if grid[op.opview.axis.value] == 1:
            with InsertionPoint(op):
                pid.replace_all_uses_with(arith.ConstantOp(pid.type, IntegerAttr.get(pid.type, 0)).result)
            op.erase()


def grid_bound(module, grid, rule=True):
    """The size per axis (x, y, z) the compile assumes of a launch: for an axis, the largest first dead
    program among the DRAM accesses whose address moves with its id, where an access is dead once one of its
    mask sizes (tts.load/store dims) is <= 0 for every later id; `grid`'s size where `rule` is off, or
    any such access (unmasked, low-bounded only, gather, ...) has no dead program; None for an axis with no id."""
    from ..dialect.pytorchsim import ProgramIdOp
    from .ir_utils import funcs, walk
    fallback = (list(grid) + [1, 1, 1])[:3] if grid else [None] * 3
    out = [None] * 3
    for fn in funcs(module):
        ops = walk(fn)
        accesses = [o for o in ops if o.name in _ACCESSES]
        for a in sorted({o.opview.axis.value for o in ops if isinstance(o.opview, ProgramIdOp)}):
            got = _get_dead_from(accesses, a) if rule else None
            got = fallback[a] if got is None else got
            out[a] = got if out[a] is None else max(out[a], got)
    return tuple(out)


_ACCESSES = {"tts.load", "tts.store", "tts.gather", "tts.scatter", "memref.load", "memref.store", "tt.load",
             "tt.store", "tt.atomic_rmw", "tt.atomic_cas"}
_READS = {"tts.load", "tts.gather", "memref.load", "tt.load"}
_DYNAMIC = -(1 << 63)


def _get_dead_from(accesses, axis):
    """The first program id of `axis` past every access that moves with it, or None when one of them has none.
    An element-masked load without one asks none where every write has one: past it nothing uses what is read."""
    firsts, unasked, writes_always = [], False, False
    for o in accesses:
        if not _is_moved_by(o, axis):
            writes_always |= o.name not in _READS
            continue
        p = _get_access_dead_from(o, axis)
        if p is None and _is_element_masked_load(o):
            unasked = True
        elif p is None:
            return None
        else:
            firsts.append((o.name in _READS, p))
    if unasked and (writes_always or all(read for read, _ in firsts)):
        return None
    firsts = [p for _, p in firsts]
    return max(firsts) if firsts else None


def _is_element_masked_load(o):
    return o.name == "tts.load" and int(o.attributes["operandSegmentSizes"][4]) == 1


def _get_access_dead_from(o, axis):
    """The first program id from which one of `o`'s mask sizes stays <= 0, or None."""
    from .ir_utils import int_array
    if o.name not in ("tts.load", "tts.store") or "static_mask_dims" not in o.attributes:
        return None
    seg = [int(x) for x in o.attributes["operandSegmentSizes"]]
    first = 1 if o.name == "tts.load" else 2
    dyn = iter(list(o.operands)[first:first + seg[1 if o.name == "tts.load" else 2]])
    gathered, best = _get_axis_masked_on_pointer(o), None
    for i, d in enumerate(int_array(o.attributes["static_mask_dims"])):
        if i == gathered:
            continue
        f = _eval_in_pid(next(dyn), axis) if d == _DYNAMIC else [(0, 0, d)]
        p = None if f is None else _get_dead_suffix(f)
        if p is not None:
            best = p if best is None else min(best, p)
    return None if best is None else max(1, best)


def _get_axis_masked_on_pointer(o):
    """The gathered axis of access `o` whose mask, one bit a row, its pointer holds, or None: the 0 among the
    access's mask sizes there says that no box bounds the axis, not that it has no rows."""
    from .ir_utils import attr_int
    from .tts_access import GATHER_PTR_OP, get_gather_ptr_facts
    ptr = producer(o.operands[0])
    if ptr is None or ptr.name != GATHER_PTR_OP or get_gather_ptr_facts(ptr)[5] is None:
        return None
    return attr_int(ptr, "gather_scatter_dim")


def _is_moved_by(o, axis):
    """Whether a program id of `axis` may reach an operand of `o`; a loop argument or unknown leaf says yes."""
    from mlir.ir import BlockArgument
    from ..dialect.pytorchsim import ProgramIdOp
    from .ir_utils import op_of, walk
    work, seen = list(o.operands), set()
    while work:
        v = work.pop()
        if v in seen:
            continue
        seen.add(v)
        if isinstance(v, BlockArgument):
            owner = op_of(v.owner.owner)
            if owner.name not in ("func.func", "linalg.generic"):
                return True
            continue
        d = op_of(v.owner)
        if isinstance(d.opview, ProgramIdOp):
            if d.opview.axis.value == axis:
                return True
            continue
        work += list(d.operands)
        for inner in walk(d):
            work += list(inner.operands)
    return False


def _eval_in_pid(v, axis, depth=0):
    """`v` as a piecewise affine function of the id of `axis`, [(start, a, b)] meaning a*p + b from start
    to the next start, or None when arith's add, sub, mul by a constant, an exact division by one, min, max and
    casts do not make it."""
    from ..dialect.pytorchsim import ProgramIdOp
    o = producer(v)
    if o is None or depth > 64:
        return None
    if isinstance(o.opview, ProgramIdOp):
        return [(0, 1, 0)] if o.opview.axis.value == axis else None
    c = const_int(v)
    if c is not None:
        return [(0, 0, c)]
    if isinstance(o.opview, _CASTS):
        return _eval_in_pid(o.operands[0], axis, depth + 1)
    if isinstance(o.opview, arith.DivSIOp):
        f, k = _eval_in_pid(o.operands[0], axis, depth + 1), const_int(o.operands[1])
        exact = f and k and not any(a % k or b % k for _, a, b in f)
        return [(s, a // k, b // k) for s, a, b in f] if exact else None
    if not isinstance(o.opview, (arith.AddIOp, arith.SubIOp, arith.MulIOp, arith.MinSIOp, arith.MaxSIOp)):
        return None
    f, g = (_eval_in_pid(x, axis, depth + 1) for x in o.operands)
    if f is None or g is None:
        return None
    if isinstance(o.opview, arith.MulIOp):
        k, h = (f, g) if f == [(0, 0, f[0][2])] else (g, f)
        return None if k != [(0, 0, k[0][2])] else [(s, a * k[0][2], b * k[0][2]) for s, a, b in h]
    cuts = sorted({s for s, _, _ in f} | {s for s, _, _ in g})
    if isinstance(o.opview, (arith.MinSIOp, arith.MaxSIOp)):
        cuts = sorted(set(cuts) | {x for s in cuts for x in _get_crossings(f, g, s, cuts)})
    out = []
    for s in cuts:
        (_, a1, b1), (_, a2, b2) = _piece_at(f, s), _piece_at(g, s)
        if isinstance(o.opview, arith.AddIOp):
            out.append((s, a1 + a2, b1 + b2))
        elif isinstance(o.opview, arith.SubIOp):
            out.append((s, a1 - a2, b1 - b2))
        else:
            lower = isinstance(o.opview, arith.MinSIOp)
            first = (a1 * s + b1, a1) <= (a2 * s + b2, a2)
            out.append((s, a1, b1) if first == lower else (s, a2, b2))
    return out


def constant_over_grid(v, grid):
    """The one value index `v` takes at every program id below `grid`'s bound (grid_bound's answer), or None:
    it must move with at most one axis whose bound is known, as arith's add, sub, mul, min and max make it."""
    c = const_int(v)
    if c is not None:
        return c
    for axis, bound in enumerate(grid or ()):
        f = _eval_in_pid(v, axis) if bound else None
        if f is None:
            continue
        seen = set()
        for i, (s, a, b) in enumerate(f):
            lo, hi = max(s, 0), min(f[i + 1][0] - 1 if i + 1 < len(f) else bound - 1, bound - 1)
            if lo <= hi:
                seen |= {a * lo + b, a * hi + b}
        return seen.pop() if len(seen) == 1 else None
    return None


def _piece_at(f, p):
    return [x for x in f if x[0] <= p][-1]


def _get_crossings(f, g, s, cuts):
    """The integer points around where the two chunks of f and g live at `s` cross, inside that segment."""
    (_, a1, b1), (_, a2, b2) = _piece_at(f, s), _piece_at(g, s)
    end = next((c for c in cuts if c > s), None)
    if a1 == a2:
        return []
    x = (b2 - b1) // (a1 - a2)
    return [p for p in (x, x + 1) if p > s and (end is None or p < end)]


def _get_dead_suffix(f):
    """The smallest p from which the piecewise affine `f` is <= 0 for every larger p, or None if it never is."""
    s, a, b = f[-1]
    if a > 0 or (a == 0 and b > 0):
        return None
    ends = [f[i + 1][0] - 1 for i in range(len(f) - 1)] + [None]
    for i in range(len(f) - 1, -1, -1):
        s, a, b = f[i]
        e = ends[i]
        if e is not None and a * e + b > 0:
            return e + 1
        if a * s + b <= 0:
            if i == 0:
                return s
            continue
        return -(-b // -a)
    return 0


class ProgramIdArgMissing(RuntimeError):
    """A function holds a program id and not the trailing i32 arguments the ABI hands it in."""


def lower_program_ids(module):
    """Each pytorchsim.program_id made the function argument the kernel object's ABI hands its axis
    (kernel_object.TRAILING_GRID_PARAMS, after the kernel's own): what the TOG and LLVM read; until then the
    op states the id's range to the integer range analysis."""
    from ..contract.kernel_object import TRAILING_GRID_PARAMS
    from ..dialect.pytorchsim import ProgramIdOp
    from mlir.ir import IntegerType
    from .ir_utils import funcs, walk
    for func in funcs(module):
        for op in [o for o in walk(func.operation) if isinstance(o.opview, ProgramIdOp)]:
            args = list(func.regions[0].blocks[0].arguments)
            tail = args[len(args) - len(TRAILING_GRID_PARAMS):]
            if len(args) < len(TRAILING_GRID_PARAMS) or not all(
                    isinstance(a.type, IntegerType) and IntegerType(a.type).width == 32 for a in tail):
                raise ProgramIdArgMissing(
                    f"{func.attributes['sym_name']} holds a program id and does not end in the "
                    f"{len(TRAILING_GRID_PARAMS)} i32 arguments {TRAILING_GRID_PARAMS}")
            axis = op.opview.axis.value
            op.results[0].replace_all_uses_with(tail[TRAILING_GRID_PARAMS.index("pid" + "XYZ"[axis])])
            op.erase()
    return module
