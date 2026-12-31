"""tpu-narrow-index-vectors: a vector of `index` that is only read cut to a narrower integer is computed at that
width. The cut of a sum, a difference or a product is the sum, difference or product of its operands' cuts, so an
arith.index_cast to iN (N below the index's 64 bits) moves up through arith.addi, subi and muli to the vectors they
start from: a scalar's broadcast (the scalar cut where it is defined, outside every loop that does not change it, then
broadcast), a splat constant, vector.step and pytorchsim.lane_id, which lower_step and lower_lane_id then make at that
width. Without it every such vector is made at 64 bits, at twice the registers of an i32 one, and narrowed where it is
compared.

An index of a fused dot's body that is compared with values from outside it alone is compared in i16 where that counts
the product's rows and columns: the bf16 values it selects then take whole registers (register_parts)."""
MARKERS = ("arith.index_cast", "pytorchsim.fused_dot")

_SGE = 5        # arith.CmpIPredicate: eq, ne and the signed orderings come first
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


def _narrow_body_compares(dot):
    """The indices of the fused `dot`'s body cast to i16, each of the values they are compared with cut to it."""
    import mlir.ir as ir
    from mlir.dialects import arith
    from ....support.ir_utils import defined_outside, elem_bits, op_of
    block, i16 = dot.regions[0].blocks[0], ir.IntegerType.get_signless(16)
    for index, size in zip(list(block.arguments)[-2:], ir.MemRefType(dot.operands[2].type).shape):
        casts = [op_of(u.owner) for u in index.uses]
        compares = [(op_of(u.owner), u.operand_number) for c in casts for u in c.results[0].uses]
        if (not compares or size >= 1 << 15
                or any(c.name != "arith.index_cast" or elem_bits(c.results[0].type) <= 16 for c in casts)
                or any(o.name != "arith.cmpi" or ir.IntegerAttr(o.attributes["predicate"]).value > _SGE
                       or not defined_outside(o.operands[1 - k], block) for o, k in compares)):
            continue
        for o, k in compares:
            with ir.InsertionPoint(dot), dot.location:
                bound = arith.TruncIOp(i16, _clamp(o.operands[1 - k], size)).result
            with ir.InsertionPoint(o), o.location:
                sides = [arith.IndexCastOp(i16, index).result, bound]
                new = arith.CmpIOp(o.attributes["predicate"], *(sides if k == 0 else sides[::-1])).result
            o.results[0].replace_all_uses_with(new)
            o.erase()
        for c in casts:
            c.erase()


def _clamp(x, n):
    """The integer `x` cut to [-1, `n`], which orders 0 up to n - 1 as `x` does, with no branch: the scalar core has no
    minimum of two."""
    import mlir.ir as ir
    from mlir.dialects import arith
    width = ir.IntegerType(x.type).width

    def const(c):
        return arith.ConstantOp(x.type, c).result

    def where_negative(v, sign):
        """`v` where `sign` is negative, else 0."""
        return arith.AndIOp(v, arith.ShRSIOp(sign, const(width - 1)).result).result
    up = arith.SubIOp(x, where_negative(arith.AddIOp(x, const(1)).result, x)).result    # below -1: -1
    past = arith.SubIOp(up, const(n)).result
    return arith.AddIOp(where_negative(past, past), const(n)).result


def run(module, **_):
    """Each cut of an index vector's sum, difference or product computed at the cut's width, and the 64-bit ops
    nothing reads any more erased."""
    import mlir.ir as ir
    from ....support.ir_utils import FUSED_DOT_OP, walk
    for dot in [o for o in walk(module.operation) if o.name == FUSED_DOT_OP]:
        _narrow_body_compares(dot)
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
