"""tpu-hoist-invariant-loads: a vector load that reads the same elements on every trip of its loop, nothing in the loop
writing them, and the elementwise ops that take only such values, moved before the loop, innermost loops first. A value
a row's elements share (a channel's scale) is then read once a row, which is where lower-dot takes what a row reads."""

MARKERS = ("affine.vector_load",)

_BROADCAST = "vector.broadcast"


def run(module, **_):
    """Innermost loops first, of those that run at least once."""
    from ....support.ir_utils import trip_count, walk
    for loop in reversed([o for o in walk(module.operation) if o.name == "affine.for"]):
        if trip_count(loop):
            _hoist(loop)


def _hoist(loop):
    """The invariant loads of `loop`'s own body and the ops taking only what is made outside it moved before it."""
    from ....support.buffer_users import buffer_root
    from ....support.math_ops import is_elementwise
    inside, written = _made_and_written(loop)
    for o in [x.operation for x in loop.regions[0].blocks[0].operations]:
        load = o.name in MARKERS
        if not (load or o.name == _BROADCAST or is_elementwise(o.name)) or any(v in inside for v in o.operands):
            continue
        if load and buffer_root(o.operands[0]) in written:
            continue
        o.move_before(loop)
        inside.difference_update(o.results)


def _made_and_written(loop):
    """The values made inside `loop`, its counter and what it carries among them, and the buffers its ops write."""
    from ....support.buffer_users import Operand, buffer_root
    from ....support.ir_utils import is_memref, walk, writes_through_this_operand
    inside, written = set(), set()
    for o in [loop] + [x for x in walk(loop) if x != loop]:
        if o != loop:
            inside.update(o.results)
        for region in o.regions:
            for block in region.blocks:
                inside.update(block.arguments)
        written.update(buffer_root(v) for i, v in enumerate(o.operands)
                       if is_memref(v) and writes_through_this_operand(o, Operand(i)))
    return inside, written
