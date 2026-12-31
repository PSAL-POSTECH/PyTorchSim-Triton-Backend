"""tpu-narrow-index-vectors: a vector of `index` that is only read cut to a narrower integer is computed at that
width. The cut of a sum, a difference or a product is the sum, difference or product of its operands' cuts, so an
arith.index_cast to iN (N below the index's 64 bits) moves up through arith.addi, subi and muli to the vectors they
start from: a scalar's broadcast (the scalar cut where it is defined, outside every loop that does not change it, then
broadcast), a splat constant, vector.step and pytorchsim.lane_id, which lower_step and lower_lane_id then make at that
width. Without it every such vector is made at 64 bits, at twice the registers of an i32 one, and narrowed where it is
compared."""
MARKERS = ("arith.index_cast",)

_ARITH = ("arith.addi", "arith.subi", "arith.muli")
_SOURCES = ("vector.step", "pytorchsim.lane_id")


def _cut(v, ty, memo):
    """`v`, a vector of index, as the vector type `ty`; built before the insertion point."""
    import mlir.ir as ir
    from mlir.dialects import arith, vector
    from ....support.ir_utils import const_int
    if v in memo:
        return memo[v]
    owner = None if isinstance(v, ir.BlockArgument) else v.owner
    name = getattr(owner, "name", None)
    elem = ir.VectorType(ty).element_type
    got = None
    if name in _ARITH:
        a, b = (_cut(x, ty, memo) for x in owner.operands)
        got = ir.Operation.create(name, results=[ty], operands=[a, b]).results[0]
    elif name == "vector.broadcast" and not isinstance(owner.operands[0].type, ir.VectorType):
        x = owner.operands[0]
        with ir.InsertionPoint.at_block_begin(x.owner) if isinstance(x, ir.BlockArgument) \
                else ir.InsertionPoint.after(x.owner):
            cut = arith.IndexCastOp(elem, x).result
        got = vector.BroadcastOp(ty, cut).result
    elif name in _SOURCES:
        attrs = {a.name: a.attr for a in (owner.attributes[k] for k in range(len(owner.attributes)))}
        if name == "pytorchsim.lane_id":
            got = ir.Operation.create(name, results=[ty], attributes=attrs).results[0]
        else:
            got = arith.IndexCastOp(ty, ir.Operation.create(name, results=[v.type], attributes=attrs).results[0]).result
    elif name == "arith.constant":
        attr = owner.attributes["value"]
        if isinstance(attr, ir.DenseElementsAttr) and attr.is_splat:
            n = int(ir.DenseIntElementsAttr(attr)[0]) & ((1 << ir.IntegerType(elem).width) - 1)
            n -= (n >> (ir.IntegerType(elem).width - 1)) << ir.IntegerType(elem).width
            got = arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(ty, ir.IntegerAttr.get(elem, n))).result
    if got is None:
        got = arith.IndexCastOp(ty, v).result
    memo[v] = got
    return got


def run(module, **_):
    """Each cut of an index vector's sum, difference or product computed at the cut's width, and the 64-bit ops
    nothing reads any more erased."""
    import mlir.ir as ir
    from ....support.ir_utils import walk
    index = ir.IndexType.get()
    casts = []

    def maker(v):
        return getattr(v.owner, "operation", v.owner)
    for o in walk(module.operation):
        if o.name != "arith.index_cast" or not isinstance(o.results[0].type, ir.VectorType):
            continue
        src, dst = ir.VectorType(o.operands[0].type), ir.VectorType(o.results[0].type)
        if src.element_type == index and isinstance(dst.element_type, ir.IntegerType) \
                and ir.IntegerType(dst.element_type).width < 64 and not isinstance(o.operands[0], ir.BlockArgument) \
                and o.operands[0].owner.name in _ARITH:
            casts.append(o)
    dead = {}               # ops to look at, each once
    for o in casts:
        with ir.InsertionPoint(o), o.location:
            got = _cut(o.operands[0], o.results[0].type, {})
        dead[maker(o.operands[0])] = None
        o.results[0].replace_all_uses_with(got)
        o.erase()
    while dead:
        o = dead.popitem()[0]
        if o.name not in _ARITH + _SOURCES + ("vector.broadcast", "arith.constant") \
                or any(True for r in o.results for _ in r.uses):
            continue
        dead.update((maker(v), None) for v in o.operands if not isinstance(v, ir.BlockArgument))
        o.erase()
    return module
