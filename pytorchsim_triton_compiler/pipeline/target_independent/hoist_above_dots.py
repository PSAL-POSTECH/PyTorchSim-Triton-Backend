"""pytorchsim-hoist-above-dots: what the elementwise readers of a dot's result read that no dot makes -- a load, and
what is computed from loads alone on fewer elements than the tile it is broadcast to -- is made before the dot, so the
array's results stream into their readers with no load to wait for in between. A loop that accumulates a dot is one.
A load another dot takes stays: it would hold the scratchpad through the dots before its own."""

from ...dialect import pytorchsim
from ...support.ir_utils import DOT_OP, funcs, name_of, op_of, producer, walk
from ...support.passes import pass_name

NAME = pass_name(__name__)

_TRANSFER = pytorchsim.TransferOp.OPERATION_NAME
_FENCE = "pytorchsim.fusion_fence"
_ALLOC = "bufferization.alloc_tensor"


def run(module, **_opts):
    """The pass over every block that holds a dot."""
    from mlir.ir import Location
    with Location.unknown():
        for f in funcs(module):
            for block in _blocks_with_dots(f.operation):
                _hoist(block)
    return module


def _blocks_with_dots(func):
    out = []
    for dot in [o for o in walk(func) if _is_dot(o)]:
        if dot.block not in out:
            out.append(dot.block)
    return out


def _is_dot(o):
    """Whether `o` is a dot or a loop whose result one accumulates."""
    from .fuse_elementwise_ops import get_accumulating_dots
    return name_of(o) == DOT_OP or name_of(o) == "scf.for" and bool(get_accumulating_dots(o))


def _hoist(block):
    """Each load after a dot that needs none, with what it reads, moved before the first dot since the last
    store; then each narrow value made from such loads, the same way. One that needs an op that cannot move stays."""
    ops = [o.operation for o in block.operations]
    at = {o: i for i, o in enumerate(ops)}
    anchor, dirty, todo = None, set(), []
    for o in ops:
        if _writes_dram(o):
            anchor = None
        elif _is_dot(o) and anchor is None:
            anchor = o
        if _is_dot(o) or any(p in dirty for p in _makers(o, at)):
            dirty.add(o)
        elif anchor is not None:
            load = name_of(o) == _TRANSFER and pytorchsim.is_load(o.opview)
            if load and _reaches_dot(o):
                continue
            if (load or _is_narrow_value(o) and _is_made_from_a_load(o)) and _can_move(o, anchor, at):
                todo.append((o, anchor, load))
    for o, a, _ in todo:
        _move(o, a, at)
    for o, _, load in todo:
        if not load:
            _fence(o)


def _reaches_dot(o):
    """Whether a dot takes `o`'s value, or one made from it."""
    seen, todo = set(), [o]
    while todo:
        for v in todo.pop().results:
            for u in v.uses:
                user = op_of(u.owner)
                if name_of(user) == DOT_OP:
                    return True
                if user not in seen:
                    seen.add(user)
                    todo.append(user)
    return False


def _writes_dram(o):
    return any(name_of(x) == _TRANSFER and not pytorchsim.is_load(x.opview) for x in [o, *walk(o)])


def _makers(o, at):
    """The ops of the block whose results `o`, or an op inside it, reads."""
    for x in [o, *walk(o)]:
        for v in x.operands:
            p = op_of(getattr(v, "owner", None))
            if p is not None and p in at:
                yield p


def _is_narrow_value(o):
    """Whether `o` is an elementwise value of its own that every reader reads only through a broadcast."""
    if name_of(o) != "linalg.generic" or len(o.results) != 1 or not _computes(o):
        return False
    uses = [op_of(u.owner) for u in o.results[0].uses]
    return bool(uses) and any(name_of(u) == "linalg.broadcast" for u in uses)


def _is_made_from_a_load(o):
    """Whether a load, or a tile a loop carries, is among what `o` is made from. One made from indices and constants alone
    each reader makes for itself (fuse-elementwise-ops)."""
    from mlir.ir import RankedTensorType
    seen, todo = {o}, [o]
    while todo:
        x = todo.pop()
        for v in [v for y in [x, *walk(x)] for v in y.operands]:
            p = producer(v)
            if name_of(p) == _TRANSFER or p is None and isinstance(v.type, RankedTensorType):
                return True
            if p is not None and p not in seen:
                seen.add(p)
                todo.append(p)
    return False


def _computes(o):
    """Whether the body does more than pass on or cast its input."""
    from .fuse_elementwise_ops import CASTS
    body = [name_of(x) for x in o.regions[0].blocks[0].operations]
    return any(n not in CASTS and n != "linalg.yield" for n in body)


def _can_move(o, anchor, at):
    """Whether `o` and each op after `anchor` it needs only read memory, if they touch any: no store to DRAM is between
    (_hoist). An alloc_tensor, which states no effects, is a tile of its own."""
    if at[o] < at[anchor]:
        return True
    reads = name_of(o) in (_TRANSFER, _ALLOC) or pytorchsim.effects_of(o) <= {"read"}
    return reads and all(_can_move(p, anchor, at) for p in _makers(o, at))


def _move(o, anchor, at):
    """`o` before `anchor`, after what it reads, moved the same way."""
    if at[o] < at[anchor]:
        return
    for p in _makers(o, at):
        _move(p, anchor, at)
    o.move_before(anchor)
    at[o] = at[anchor] - 0.5


def _fence(o):
    """Keeps the fusion from making `o` again in each reader."""
    from mlir.ir import InsertionPoint, Operation
    r = o.results[0]
    uses = [(u.owner, u.operand_number) for u in r.uses]
    with InsertionPoint.after(o):
        f = Operation.create(_FENCE, results=[r.type], operands=[r])
    for owner, n in uses:
        if name_of(op_of(owner)) == "linalg.broadcast":
            owner.operands[n] = f.results[0]
