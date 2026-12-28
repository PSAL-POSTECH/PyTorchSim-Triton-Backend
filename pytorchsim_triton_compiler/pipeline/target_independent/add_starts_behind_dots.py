"""pytorchsim-add-starts-behind-dots: where one elementwise op makes a dot's start and one reads its result, the dot
sums from zero and the start is added behind it: fuse-elementwise-ops makes the ops one loop, which can run at the
dot's pops, and no loop stores the start for the dot to read back. The ops that read the result move right behind the
dot first: a loop further on would read it from the tile the pops are stored in."""

from ...support.ir_utils import (
    DOT_OP, elementwise_generic, funcs, indexing_maps, name_of, op_of, producer, rank_of, walk, zero_of)


_OF_TILES = ("linalg.generic", "linalg.broadcast", "linalg.fill", "linalg.reduce")


def run(module, **_opts):
    """Every dot of `module` but a batch of them, at whose pops no loop runs."""
    from mlir.ir import Location
    with Location.unknown():
        for func in funcs(module):
            for dot in [o for o in walk(func.operation) if o.name == DOT_OP and rank_of(o.results[0]) == 2]:
                _move_readers_behind(dot)
                if _is_between_elementwise_ops(dot):
                    _rewrite_start(dot)
    return module


def _is_between_elementwise_ops(dot):
    """Whether an elementwise op beside `dot` makes its start, for it alone and of what its pops can read, and another
    alone reads its result, in the next loop."""
    start = dot.operands[2]
    around = [producer(start), *_readers(dot)]
    return (len(around) == 2 and all(_is_elementwise(o) and o.block == dot.block for o in around)
            and len(list(start.uses)) == 1 and _reads_alike(start) and _is_read_by_the_next_loop(dot))


def _readers(op):
    return {op_of(u.owner) for r in op.results for u in r.uses}


def _is_elementwise(op):
    """Whether `op` makes each element of its tiles of the same one of each tile it takes."""
    if name_of(op) != "linalg.generic":
        return False
    maps, args = indexing_maps(op), list(op.regions[0].blocks[0].arguments)
    return all(m == maps[0] for m in maps) and not any(list(a.uses) for a in args[-len(op.results):])


def _reads_alike(tile):
    """Whether fuse-elementwise-ops makes `tile` in one loop that reads the same element of each tile it takes, none of
    them a dot's result, at whose pops the loop runs. A tile that several ops read is one it takes."""
    op = producer(tile)
    if name_of(op) not in ("linalg.generic", "linalg.broadcast") or len(list(tile.uses)) > 1:
        return name_of(op) != DOT_OP
    return _is_elementwise(op) and all(_reads_alike(v) for v in list(op.operands)[:-len(op.results)])


def _is_read_by_the_next_loop(dot):
    """Whether the loop that reads `dot`'s result is the next behind it. fuse-elementwise-ops makes it of the readers in
    turn, where the last of them stands, and of what is made for them alone."""
    ops = [o.operation for o in dot.block.operations]
    last = (dot, *_readers_in_turn(dot))[-1]
    loop = {last}
    for op in reversed(ops[ops.index(dot) + 1:ops.index(last)]):
        if op.name.startswith(("arith.", "tensor.")):
            continue
        if op.name not in ("linalg.generic", "linalg.broadcast", "linalg.fill") or not _readers(op) <= loop:
            return False
        loop.add(op)
    return True


def _readers_in_turn(dot):
    """The op of `dot`'s block that alone reads its result, the one that alone reads that one's, and so on."""
    turn, readers = [], _readers(dot)
    while len(readers) == 1 and (op := readers.pop()).block == dot.block and op.name == "linalg.generic":
        turn.append(op)
        readers = _readers(op)
    return turn


def _move_readers_behind(dot):
    """Moves the ops that read `dot`'s result in turn right behind it, and what they take that is made between ahead of
    it. Not where their loop is the next already or folds, or where they take what is not made of tiles alone."""
    turn = _readers_in_turn(dot)
    if (not turn or _is_read_by_the_next_loop(dot)
            or any(o.name == "linalg.reduce" for o in _readers(turn[-1]))):
        return
    ops = [o.operation for o in dot.block.operations]
    between = [o for o in ops[ops.index(dot) + 1:ops.index(turn[-1])] if o not in turn]
    taken, todo = set(), list(turn)
    while todo:
        op = todo.pop()
        made = {producer(v) for o in (op, *walk(op)) for v in o.operands} & set(between) - taken
        taken |= made
        todo += made
    if all(o.name in _OF_TILES or o.name.startswith(("arith.", "tensor.")) for o in taken):
        for op in between:
            if op in taken:
                op.move_before(dot)
        for op in reversed(turn):
            op.move_after(dot)


def _rewrite_start(dot):
    """`dot` from a zero tile, and its result plus the start it had in its result's place."""
    from mlir.dialects import arith, linalg, tensor
    from mlir.ir import InsertionPoint, IntegerType, RankedTensorType
    start, got = dot.operands[2], dot.results[0]
    ty = RankedTensorType(start.type)
    with InsertionPoint(dot), dot.location:
        dot.operands[2] = linalg.fill(zero_of(ty.element_type), outs=[tensor.EmptyOp(ty.shape, ty.element_type).result])
    add = arith.AddIOp if isinstance(ty.element_type, IntegerType) else arith.AddFOp
    with InsertionPoint.after(dot):
        total = elementwise_generic([got, start], ty.element_type, lambda a, b: add(a, b).result, dot.location)
    got.replace_all_uses_except(total, producer(total))
