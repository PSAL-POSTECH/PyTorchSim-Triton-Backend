"""pytorchsim-hoist-invariant-transfers: a load that reads the same elements on every trip of its loop, from an argument
nothing in the loop stores to, and what is computed from such loads alone, its checks too, moved before the loop,
innermost loops first. Triton's own licm moves no load out of a loop that stores. Two arguments are two buffers, as
pipeline-loops has them."""

from ...dialect.pytorchsim import TransferOp, is_load, is_memory_effect_free
from ...support.ir_utils import funcs, is_memref, op_of, trip_count, walk

MARKERS = (TransferOp.OPERATION_NAME,)

_TILE = "bufferization.alloc_tensor"
_CHECK = "cf.assert"
_CONVERT = "ttg.convert_layout"


def run(module, **_opts):
    for func in funcs(module):
        for loop in reversed([o for o in walk(func.operation) if o.name == "scf.for"]):
            if trip_count(loop):
                _hoist(loop)
    return module


def _hoist(loop):
    """A tile's allocation goes only with everything that takes it: one a trip fills stays the trip's own."""
    body = [o.operation for o in loop.regions[0].blocks[0].operations][:-1]
    stored = [x.opview.dram_arg for x in walk(loop) if x.name == TransferOp.OPERATION_NAME and not is_load(x.opview)]
    unknown = any(_writes_unnamed(x) for x in walk(loop))
    stays = set()
    while True:
        moved, inside = [], set(loop.regions[0].blocks[0].arguments)
        for o in body:
            if o not in stays and _may_move(o, stored, unknown) and not any(
                    v in inside for x in [o, *walk(o)] for v in x.operands):
                moved.append(o)
            else:
                inside.update(o.results)
        held = [o for o in moved if o.name == _TILE and any(op_of(u.owner) not in moved for u in o.results[0].uses)]
        if not held:
            break
        stays.update(held)
    if any(o.name == TransferOp.OPERATION_NAME for o in moved):
        for o in moved:
            o.move_before(loop)


def _may_move(o, stored, unknown):
    if o.name == TransferOp.OPERATION_NAME:
        return is_load(o.opview) and len(o.results) == 1 and not unknown and o.opview.dram_arg not in stored
    return o.name in (_TILE, _CHECK, _CONVERT) or is_memory_effect_free(o)


def _writes_unnamed(o):
    """Whether `o` may write memory no transfer names: it takes a buffer and is no transfer, view or read."""
    from ...dialect.pytorchsim import effects_of
    return (o.name != TransferOp.OPERATION_NAME and not len(o.regions) and any(is_memref(v) for v in o.operands)
            and not effects_of(o) <= {"read"})
