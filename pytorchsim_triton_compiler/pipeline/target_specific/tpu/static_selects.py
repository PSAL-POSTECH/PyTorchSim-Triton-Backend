"""tpu-static-selects: a select whose condition is the same for every program and lane, the first rows of a register or the
rest of them, as the shuffle of its two values that it is. llc writes those rows under a shorter vector length, in the
load that reads them where there is one: the core takes a mask from register 0 alone, which every other condition would
have to be copied into."""
MARKERS = ("arith.select",)

IN_LOAD = "pytorchsim.in_load"
"""On a shuffle: llc writes it in the load its first value comes from, which then loads over the second one, under a
vector length of the rows it takes of it."""

_COMPARE = {0: "__eq__", 1: "__ne__", 2: "__lt__", 3: "__le__", 4: "__gt__", 5: "__ge__"}
_INTEGER = {"arith.addi": "__add__", "arith.subi": "__sub__", "arith.muli": "__mul__", "arith.andi": "__and__",
            "arith.ori": "__or__"}
_CASTS = ("arith.index_cast", "arith.trunci", "arith.extsi")


def _values(v, memo):
    """The integers of `v`, a vector or a scalar, as a tuple where the program states them, else None: what its type holds
    of them, as a sum that does not fit it wraps; the index of a loop of one trip is where the loop starts."""
    import mlir.ir as ir
    from ....support.ir_utils import elem_bits, loop_bounds, producer, trip_count
    if v not in memo:
        memo[v], op = None, producer(v)
        if op is not None:
            n = ir.VectorType(v.type).shape[0] if isinstance(v.type, ir.VectorType) else 1
            got = _of(op, n, [lambda x=x: _values(x, memo) for x in op.operands])
            if got is not None:
                half = 1 << elem_bits(getattr(v.type, "element_type", v.type)) - 1
                memo[v] = tuple((x + half) % (2 * half) - half for x in got)
        elif isinstance(v, ir.BlockArgument):
            loop = v.owner.owner
            if loop.name in ("affine.for", "scf.for") and v.arg_number == 0 and trip_count(loop) == 1:
                memo[v] = (loop_bounds(loop)[0],)
    return memo[v]


def _of(op, n, operands):
    import mlir.ir as ir
    from ....support.ir_utils import const_int
    if op.name == "vector.step":
        return tuple(range(n))
    if op.name == "arith.constant":
        attr = op.attributes["value"]
        if isinstance(attr, ir.DenseIntElementsAttr):
            return tuple(int(x) for x in attr)
        c = const_int(op.results[0])
        return None if c is None else (c,)
    if op.name == "vector.broadcast":
        c = operands[0]()
        return None if c is None or len(c) != 1 else c * n
    if op.name in _CASTS:
        return operands[0]()
    if op.name == "vector.shuffle":
        a, b = operands[0](), operands[1]()
        mask = [int(k) for k in ir.DenseI64ArrayAttr(op.attributes["mask"])]
        return None if a is None or b is None or min(mask) < 0 else tuple((a + b)[k] for k in mask)
    if op.name in _INTEGER or op.name == "arith.cmpi":
        a = operands[0]()
        b = None if a is None else operands[1]()
        how = _INTEGER.get(op.name) or _COMPARE.get(ir.IntegerAttr(op.attributes["predicate"]).value)
        return None if b is None or how is None else tuple(int(getattr(x, how)(y)) for x, y in zip(a, b))
    return None


def run(module, **_):
    """Each select of two vectors whose condition holds for the first rows alone, or for all but them, as a shuffle."""
    import mlir.ir as ir
    from ....support.ir_utils import walk
    memo = {}
    for op in [o for o in walk(module.operation) if o.name == "arith.select"]:
        cond, x, y = op.operands
        if not isinstance(cond.type, ir.VectorType) or ir.VectorType(cond.type).rank != 1:
            continue
        holds = _values(cond, memo)
        if holds is None:
            continue
        n, kept = len(holds), sum(1 for h in holds if h)
        first, rest, k = (x, y, kept) if holds[0] else (y, x, n - kept)
        if any(bool(h) != (bool(holds[0]) == (j < k)) for j, h in enumerate(holds)):
            continue
        if k == n:
            op.results[0].replace_all_uses_with(first)
        else:
            with ir.InsertionPoint(op), op.location:
                mask = ir.DenseI64ArrayAttr.get([j if j < k else n + j for j in range(n)])
                short, attributes = _load_of(first, op), {"mask": mask}
                if short is not None:
                    attributes[IN_LOAD] = ir.UnitAttr.get()
                new = ir.Operation.create("vector.shuffle", results=[op.results[0].type],
                                          operands=[first if short is None else short, rest],
                                          attributes=attributes).results[0]
            op.results[0].replace_all_uses_with(new)
        op.erase()
        if k < n and short is not None:
            first.owner.erase()


def _load_of(v, reader):
    """`v`, a vector that `reader` alone reads from the scratchpad, as a load that stands where `reader` does; None where
    `v` is no such load or something is written between."""
    import mlir.ir as ir
    from ....dialect.pytorchsim import effects_list
    from ....support.ir_utils import producer
    load = producer(v)
    if load is None or load.name != "affine.vector_load" or len(list(v.uses)) != 1 or load.block != reader.block:
        return None
    between = [o.operation for o in load.block.operations]
    for o in between[between.index(load) + 1:between.index(reader)]:
        if effects_list(o) is None or any(mode != "read" for mode, _, _ in effects_list(o)):
            return None
    return ir.Operation.create("affine.vector_load", results=[v.type], operands=list(load.operands),
                               attributes={"map": load.attributes["map"]}).results[0]
