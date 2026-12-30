"""carried_buffers: the buffers a for loop hands on from trip to trip as iter_args, in turn (a rotating buffer): which
ones a value may be, and whether the values of one loop are ever one buffer."""
from ..dialect.pytorchsim import view_root
from .ir_utils import is_memref, op_of

FOR_LOOPS = ("scf.for", "affine.for")


def get_carried(v):
    """(the loop, its init, what a trip yields) of `v`, a for loop's iter_arg or result; None for another value."""
    from mlir.ir import BlockArgument
    if isinstance(v, BlockArgument):
        loop, k = op_of(v.owner.owner), v.arg_number - 1
    else:
        loop, k = op_of(v.owner), getattr(v, "result_number", -1)
    if k < 0 or loop is None or loop.name not in FOR_LOOPS:
        return None
    return loop, get_inits(loop)[k], get_yielded(loop)[k]


def get_inits(loop):
    operands = list(loop.operands)
    return operands[len(operands) - len(loop.results):]


def get_yielded(loop):
    ops = loop.regions[0].blocks[0].operations
    return list(op_of(ops[len(ops) - 1]).operands)


def get_reaching_values(v):
    """The values `v` may be: itself, or, through iter_args, loop results and views, each init they start from."""
    out, todo, seen = [], [v], set()
    while todo:
        v = todo.pop(0)
        v = view_root(v) if is_memref(v) else v
        if v in seen:
            continue
        seen.add(v)
        carried = get_carried(v)
        if carried is None:
            out.append(v)
        else:
            todo += carried[1:]
    return out


def permutes(loop):
    """Whether each trip of `loop` hands on the memrefs it was handed, each once: in another order or as they were."""
    args = [a for a in list(loop.regions[0].blocks[0].arguments)[1:] if is_memref(a)]
    handed = _expand([v for v in get_yielded(loop) if is_memref(v)])
    return handed is not None and len(set(handed)) == len(handed) and set(handed) == set(args)


def _expand(values):
    """`values` with the results of each inner loop that permutes its memrefs as its inits; None when one does not."""
    out, seen = [], set()
    for v in values:
        carried = get_carried(v)
        if carried is None or v in list(carried[0].regions[0].blocks[0].arguments):
            out.append(v)
        elif carried[0] not in seen:
            seen.add(carried[0])
            inner = _expand([x for x in get_inits(carried[0]) if is_memref(x)]) if permutes(carried[0]) else None
            if inner is None:
                return None
            out += inner
    return out


def are_carried_apart(v, is_fresh):
    """Whether the memrefs the loop of the iter_arg or result `v` carries are different buffers on every trip: it
    permutes them, and starts from different ones, each a buffer `is_fresh` says nothing else names."""
    loop = get_carried(v)[0]
    inits = [view_root(x) for x in get_inits(loop) if is_memref(x)]
    return len(set(inits)) == len(inits) and permutes(loop) and all(is_fresh(x) for x in inits)
