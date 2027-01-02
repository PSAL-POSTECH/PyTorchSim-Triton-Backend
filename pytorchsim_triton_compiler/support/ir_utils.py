"""Small helpers shared across the MLIR passes."""

import functools
import math

import mlir.ir as ir
from mlir.dialects import affine, arith, linalg, memref, vector
from mlir.ir import (
    AffineMap, AffineMapAttr, ArrayAttr, Attribute, BlockArgument, Context, DenseI32ArrayAttr, FloatAttr,
    FloatType, IndexType, InsertionPoint, IntegerAttr, IntegerType, MemRefType, Module, OpaqueAttr,
    OpaqueType, Operation, RankedTensorType, ShapedType, StringAttr, Type, VectorType)
from ..dialect.pytorchsim import (
    TRANSFER_OPS, effects_on, is_load, is_view_like, native, operand_number, ops_named, view_root)


def walk_ops(block):
    """Every op under `block` in program order, recursing into regions."""
    for op in list(block.operations):
        yield op
        for region in op.operation.regions:
            for b in region.blocks:
                yield from walk_ops(b)


def walk(op, *patterns):
    """Every Operation under `op`, not `op` itself, in pre-order; with `patterns`, those that
    one of them matches (ops_named)."""
    return ops_named(op, *patterns or "*")


def reassoc_groups(op):
    """A reassociation's groups, as source axes per result axis, or None."""
    try:
        return [[IntegerAttr(x).value for x in ArrayAttr(g)]
                for g in ArrayAttr(op.attributes["reassociation"])]
    except (KeyError, TypeError, ValueError):
        return None


def CommonFactors(a, b):
    """Upstream's (util.cc): the `(i, j)` bounds where `a[:i]` and `b[:j]` have one product, first
    to last."""
    from math import prod
    if list(a) == list(b):
        return [(i, i) for i in range(len(a) + 1)]
    bounds, i, j, prior_i, prior_j = [], 0, 0, -1, -1
    while i < len(a) and j < len(b) and a[i] == b[j]:
        prior_i, prior_j = i, j
        bounds.append((i, j))
        i, j = i + 1, j + 1
    if prod(a[i:]) != prod(b[j:]):
        return [(0, 0), (len(a), len(b))]
    if prod(a[i:]) == 0:
        return bounds + [(i, j), (len(a), len(b))]
    pa = pb = 1
    while True:
        if pa == pb and (i > prior_i or j > prior_j):
            prior_i, prior_j = i, j
            bounds.append((i, j))
            continue
        in_a, in_b = i < len(a), j < len(b)
        if not (in_a or in_b):
            return bounds
        next_a = pa < pb or (in_a and (not in_b or (pa == pb and a[i] <= b[j])))
        next_b = pb < pa or (in_b and (not in_a or (pb == pa and b[j] <= a[i])))
        if next_a:
            pa, i = pa * a[i], i + 1
        if next_b:
            pb, j = pb * b[j], j + 1


def is_reshape_shape(v):
    """Is `v` only ever the new shape a reshape takes -- a list of sizes, not a tile?"""
    uses = list(v.uses)
    return bool(uses) and all(name_of(op_of(u.owner)) in ("tensor.reshape", "memref.reshape")
                              and u.operand_number == 1 for u in uses)


def elem_type(x):
    """The element type of a value OR a type -- itself when it is not a tile."""
    ty = getattr(x, "type", x)
    try:
        return ShapedType(ty).element_type
    except (TypeError, ValueError):
        return ty


def elem_bits(ty):
    """Width of one element in bits."""
    if isinstance(ty, IndexType):
        return 64
    return (IntegerType(ty).width if isinstance(ty, IntegerType)
            else FloatType(ty).width)


def elem_bytes(ty):
    """Bytes one element occupies IN MEMORY, which is not elem_bits / 8."""
    return max(elem_bits(ty), 8) // 8


def _shape_of(v):
    try:
        return list(ShapedType(v.type).shape)
    except (TypeError, ValueError):
        return None


def rank_of(v):
    """Rank of a shaped value, or None if it is not one (a scalar)."""
    got = _shape_of(v)
    return None if got is None else len(got)


def _i64_signed(v):
    v &= 0xFFFFFFFFFFFFFFFF
    return v - (1 << 64) if v >= (1 << 63) else v

def op_of(x):
    """An Operation from an OpView, an Operation, or a use's owner."""
    return getattr(x, "operation", x)


def attrs_of(op):
    """`{name: attr}` of every attribute `op` carries, as Operation.create takes them."""
    return dict(op.attributes.items())


def int_array(a):
    """A DenseI64ArrayAttr / ArrayAttr read into a python list."""
    return [int(a[i]) for i in range(len(a))]


def view_source(o):
    """The buffer `o` is a view of in its own memory space (its ViewLikeOpInterface source), or None:
    `o` is no view, casts into another space, or is None or a block."""
    o = op_of(o) if o is not None else None
    if not isinstance(o, Operation) or not is_view_like(o):
        return None
    dests = [r for r in o.results if view_root(r) != r]
    if not dests:
        return None
    srcs = [x for x in o.operands if view_root(x) == view_root(dests[0])]
    if len(srcs) != 1:
        raise ValueError(f"a view of {len(srcs)} source buffers, not one: {o}")
    return srcs[0]


def is_view(o):
    """Is `o` a view: another name for the same elements of a buffer in that buffer's memory space?"""
    return view_source(o) is not None


def get_uses_through_views(v):
    """The uses of `v` and of every view of it by an op that is no view."""
    out, todo = [], [v]
    while todo:
        for u in todo.pop().uses:
            o = op_of(u.owner)
            if is_view(o):
                todo.extend(o.results)
            else:
                out.append(u)
    return out


def is_get_global(o):
    """Is `o` a memref.get_global, the name a function gives a module's memref.global? None is none."""
    return o is not None and op_of(o).name == memref.GetGlobalOp.OPERATION_NAME


def is_global(o):
    """Is `o` a memref.global, a buffer the module declares? None is none."""
    return o is not None and op_of(o).name == memref.GlobalOp.OPERATION_NAME


def name_of(x):
    """`x`'s op name, or None when `x` does not have one."""
    return getattr(x, "name", None)


def values(op):
    """Every Value under `op`: each block's arguments and each op's results."""
    out = []

    def rec(o):
        for region in o.regions:
            for block in region.blocks:
                out.extend(block.arguments)
                for inner in list(block.operations):
                    out.extend(inner.operation.results)
                    rec(inner.operation)

    rec(op)
    return out


def opaque_parts(x):
    """(dialect, mnemonic, body) of a type or attribute whose dialect has no bindings here, read
    from its opaque form `!d.m<body>` / `#d.m<body>`; None for one that is not opaque."""
    if not isinstance(x, (OpaqueAttr, OpaqueType)):
        return None
    data = x.data
    data = data.decode() if isinstance(data, bytes) else data
    mnemonic, _, body = data.partition("<")
    return x.dialect_namespace, mnemonic, body[:-1] if body.endswith(">") else body


_PTR_TYPEID = []


def is_type(ty, dialect, mnemonic):
    """Whether `ty` is `!dialect.mnemonic<..>`: by TypeID for a dialect registered here, by the
    opaque form's dialect and mnemonic for one that is not."""
    parts = opaque_parts(ty)
    if parts is not None:
        return parts[:2] == (dialect, mnemonic)
    if (dialect, mnemonic) != ("ptr", "ptr"):
        return False
    if not _PTR_TYPEID:
        _PTR_TYPEID.append(Type.parse("!ptr.ptr<#ptr.generic_space>", context=ty.context).typeid)
    return ty.typeid == _PTR_TYPEID[0]


def holds_type(x, dialect, mnemonic):
    """Whether a value or type is `!dialect.mnemonic` itself or a tile of it."""
    return is_type(elem_type(x), dialect, mnemonic)


def attr_is(attr, text):
    """Whether `attr` is the attribute `text` spells -- an enum with no Python class here."""
    return attr == Attribute.parse(text, context=attr.context)


def enum_of(attr, form, names):
    """The name in `names` whose `form % name` is `attr`, else None."""
    return next((n for n in names if attr_is(attr, form % n)), None)


def opaque_body_attr(x, dialect, mnemonic):
    """The `<...>` body of the opaque attribute `#dialect.mnemonic<...>`, parsed as an attribute of
    its own; None when `x` is not that attribute."""
    parts = opaque_parts(x)
    if parts is None or parts[:2] != (dialect, mnemonic):
        return None
    return Attribute.parse(parts[2], context=x.context)


def producer(v):
    """The op that defines `v`, or None if a block argument does."""
    if isinstance(v, BlockArgument):
        return None
    return op_of(v.owner)


def get_op_in_block(op, block):
    """`op`, or the op of `block` it is inside; None when it is outside."""
    while op is not None and op.block != block:
        op = op_of(op.parent) if op.parent is not None and op.parent.name != "func.func" else None
    return op


def places_in_walk(ops):
    """Per op of `ops`, all of one function, a key that orders them as a walk of it meets them: where it, and first each
    op around it, stands in its region, block and block's ops."""
    around, of_block = [], {}
    for op in ops:
        around.append([])
        while op.name != "func.func":
            around[-1].append((op.block, len(of_block.setdefault(op.block, []))))
            of_block[op.block].append(op)
            op = op_of(op.parent)
    at = {}
    for block, held in of_block.items():
        blocks = [b for region in op_of(block.owner).regions for b in region.blocks]
        at[block] = [(blocks.index(block), k) for k in native().positions(held)]
    return [tuple(at[block][k] for block, k in reversed(chain)) for chain in around]


def operand_segments(op):
    """`operandSegmentSizes` as a plain list of ints -- which operands are `ins` and which are
    `outs`, on every linalg op."""
    a = op.attributes["operandSegmentSizes"]
    return [a[i] for i in range(len(a))]


def unread_destinations(op):
    """The operand slots of a linalg op's `outs` its body never reads."""
    if not (name_of(op) or "").startswith("linalg."):
        return set()
    return {k for k in range(len(op.operands) - len(op.results), len(op.operands)) if is_unread_destination(op, k)}


def is_unread_destination(op, slot):
    """Whether the body of the linalg op `op` never reads its operand `slot`, one of its `outs`."""
    if not op.regions or not op.regions[0].blocks:
        return False
    arguments = op.regions[0].blocks[0].arguments
    return len(arguments) == len(op.operands) and next(iter(arguments[slot].uses), None) is None


def bounds_lives_only(op):
    """Does `op` only begin or end buffers' lives: no region, and all it states of each memref it
    takes or makes is an allocate, or all of it a free?"""
    return native().bounds_lives_only(op_of(op))


def touches_data(o, use):
    """Is the buffer `o` takes at this operand something `o` may read or write? Not when all `o`
    states of it is a free or its transfers in flight (a wait's landing)."""
    return effects_on(o, o.operands[use.operand_number]) not in (frozenset({"free"}),
                                                                 frozenset({"sync"}))


def writes_through_this_operand(o, use):
    """Does `o` write the buffer it takes at this operand? Not when all `o` states of it is a read."""
    if not touches_data(o, use) or effects_on(o, o.operands[use.operand_number]) == frozenset({"read"}):
        return False
    nm = o.name
    i = use.operand_number
    if nm in ("affine.vector_store", "vector.store", "memref.store", "memref.copy"):
        return i == 1
    if nm in TRANSFER_OPS:
        into = "sram" if is_load(o) else "dram"
        return i == operand_number(o, into)
    if nm in ("linalg.transpose", "linalg.copy"):
        return i == 1
    if nm == "linalg.reduce":
        n = len(o.operands)
        return i >= n // 2 if n and not n % 2 else True
    if nm in DOT_OPS:
        return i == 2 or nm == FUSED_DOT_OP and i in range(2, 3 + operand_segments(o)[3])
    if nm in ("linalg.generic", "linalg.broadcast", "linalg.fill", "linalg.map"):
        try:
            n_in = operand_segments(o)[0]
        except Exception:
            return True
        return i >= n_in
    if nm in ("affine.vector_load", "vector.load", "vector.transfer_read", "memref.load", "affine.load"):
        return False
    if nm in ("scf.yield", "scf.condition", "func.return"):
        return False
    return True


def reads_through_this_operand(o, use):
    """Does `o` read the buffer it takes at this operand? Not when all `o` states of it is a write."""
    if not touches_data(o, use) or effects_on(o, o.operands[use.operand_number]) == frozenset({"write"}):
        return False
    if not writes_through_this_operand(o, use):
        return True
    nm = o.name
    if nm in ("linalg.reduce", DOT_OP):
        return True
    if nm == FUSED_DOT_OP:
        return use.operand_number == 2
    if nm == "linalg.generic":
        return any(True for _ in o.regions[0].blocks[0].arguments[use.operand_number].uses)
    return nm not in ("affine.vector_store", "vector.store", "memref.store", "memref.copy", "linalg.transpose",
                      "linalg.copy", "linalg.fill", "linalg.broadcast", "linalg.map",
                      *TRANSFER_OPS)


FOR_INITS = 3
FOR_ARGS = 1
CONDITION_VALUES = 1


def get_condition_forwarded(while_op):
    """What `scf.condition` hands on, in result order: the working region's block arguments and the
    loop's results."""
    for region in while_op.regions:
        ops = region.blocks[0].operations
        term = ops[len(ops) - 1].operation
        if term.name == "scf.condition":
            return list(term.operands)[CONDITION_VALUES:]
    raise ValueError(f"scf.while with no scf.condition: {while_op}")


def is_memref(x):
    """Is this value or type a ranked memref? Told by its type id, not by a cast that raises."""
    return getattr(x, "type", x).typeid == MemRefType.static_typeid


_FACTS = {}


def module_facts(path, module=None):
    """(attributes, symbols) of the module file at `path`: its attributes, a string one as its value and any
    other as True, and the names of its top-level symbols. Parsed once per version of the file; `module`, the
    one just written there or whose file is not written, is read instead."""
    import os
    st = os.stat(path) if os.path.exists(path) else None
    key = (os.path.realpath(path), st and st.st_mtime_ns, st and st.st_size)
    if module is None and key in _FACTS:
        return _FACTS[key]
    if module is None:
        ctx = Context()
        ctx.allow_unregistered_dialects = True
        with ctx, open(path) as f:
            return _FACTS.setdefault(key, _facts(Module.parse(f.read()), StringAttr))
    _FACTS[key] = _facts(module, StringAttr)
    return _FACTS[key]


def _facts(module, StringAttr):
    held = module.operation.attributes
    attrs = {n: held[n].value if isinstance(held[n], StringAttr) else True for n in held}
    symbols = {StringAttr(o.attributes["sym_name"]).value for o in module.body.operations
               if "sym_name" in o.attributes}
    return attrs, symbols


def strides_and_offset(x):
    """(strides, offset) a memref TYPE states, or None when it states no strided layout."""
    try:
        strides, offset = MemRefType(
            getattr(x, "type", x)).get_strides_and_offset()
        return list(strides), offset
    except (TypeError, ValueError, NotImplementedError):
        return None


def is_shaped(v):
    """Is this value a tile rather than one element?"""
    try:
        ShapedType(v.type)
        return True
    except (TypeError, ValueError):
        return False


def zero_of(elem, loc=None):
    """A zero constant of `elem`, integer or float."""
    try:
        attr = IntegerAttr.get(IntegerType(elem), 0)
    except (TypeError, ValueError):
        attr = FloatAttr.get(elem, 0.0)
    kw = {"loc": loc} if loc is not None else {}
    return arith.ConstantOp(elem, attr, **kw).result


def splat(value, like, loc):
    """`value` (a scalar) broadcast to `like`'s shape, or itself if `like` is one."""
    if not is_shaped(like):
        return value
    st = ShapedType(like.type)
    shape, elem = list(st.shape), st.element_type
    ty = RankedTensorType.get(shape, elem, RankedTensorType(like.type).encoding)
    empty = Operation.create("tensor.empty", results=[ty]).results[0]
    fill = Operation.create(
        "linalg.fill", results=[ty],
        operands=[value, empty],
        attributes={"operandSegmentSizes": DenseI32ArrayAttr.get([1, 1])},
        regions=1, loc=loc)
    blk = fill.regions[0].blocks.append(elem, elem)
    with InsertionPoint(blk):
        linalg.YieldOp([blk.arguments[0]])
    return fill.results[0]


def const_index(n):
    """An `index` constant."""
    ty = IndexType.get()
    return arith.ConstantOp(ty, IntegerAttr.get(ty, n)).result


LANES_ATTR = "ttg.threads-per-warp"


def lanes_of_module(module):
    """The lane count `module` was made for: its LANES_ATTR, as Triton wrote it. A module that does
    not say is refused by name -- Triton's own default (32) is no machine's answer here."""
    attrs = module.operation.attributes
    if LANES_ATTR not in attrs:
        raise ValueError(f"the module does not say the lane count it was made for ({LANES_ATTR})")
    if not isinstance(attrs[LANES_ATTR], IntegerAttr):
        raise ValueError(f"the module's {LANES_ATTR} is not an integer: {attrs[LANES_ATTR]}")
    return IntegerAttr(attrs[LANES_ATTR]).value


def funcs(module, name="func.func"):
    """Every top-level function WITH A BODY."""
    return [op for op in module.body.operations
            if op.operation.name == name
            and len(op.operation.regions[0].blocks) > 0]


def parallel_iterator():
    """`#linalg.iterator_type<parallel>`."""
    return Attribute.parse("#linalg.iterator_type<parallel>")


def iterator_types(op):
    """`op`'s iterator kinds (attributes), or None when it has none."""
    if "iterator_types" not in op.attributes:
        return None
    return list(ArrayAttr(op.attributes["iterator_types"]))


DOT_OP = "pytorchsim.dot"
FUSED_DOT_OP = "pytorchsim.fused_dot"
DOT_OPS = (DOT_OP, FUSED_DOT_OP)


def array_kind(op):
    """"matmul" or "batch_matmul" for the ops the matrix unit takes, DOT_OPS, by the rank of the product;
    else None."""
    if name_of(op) not in DOT_OPS:
        return None
    return "matmul" if rank_of(op.operands[2]) == 2 else "batch_matmul"


def indexing_maps(op):
    """`op`'s indexing maps as AffineMaps, or None when it has none."""
    if "indexing_maps" not in op.attributes:
        return None
    return [AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]


def is_held_row(m):
    """Whether the map `m` of two dims has the second for its last result and the constant 0 for the others, one at least:
    a row every lane holds."""
    from mlir.ir import AffineConstantExpr, AffineDimExpr
    *others, last = m.results
    return (m.n_dims == 2 and len(others) > 0 and all(isinstance(e, AffineConstantExpr) for e in others)
            and isinstance(last, AffineDimExpr) and AffineDimExpr(last).position == 1)


def set_indexing_maps(op, maps):
    """Write `maps` (AffineMaps) back as `op`'s indexing_maps."""
    op.attributes["indexing_maps"] = ArrayAttr.get(
        [AffineMapAttr.get(m) for m in maps])


def rename_loops(op, place):
    """Loop k of the linalg op `op`, all its loops parallel, is its loop `place`[k] from here on: in its maps and in
    what its body reads of the loops' indices."""
    turned = AffineMap.get_permutation(place)
    set_indexing_maps(op, [AffineMap.get(m.n_dims, m.n_symbols, [e.compose(turned) for e in m.results])
                           for m in indexing_maps(op)])
    for o in walk(op):
        if o.name == "linalg.index":
            dim = IntegerAttr(o.attributes["dim"])
            o.attributes["dim"] = IntegerAttr.get(dim.type, place[dim.value])


BRANCH_OPS = ("scf.if", "affine.if", "scf.index_switch")
"""The ops whose regions are the arms of a branch: control passes one of them, or none."""


def within(op, nest):
    """Whether the op `op` is `nest` or inside it."""
    while op is not None and op != nest:
        op = op_of(op).parent
    return op is not None


def next_op(op):
    """The op after `op` in its block: its block's terminator follows every non-terminator."""
    ops = [o.operation for o in op.block.operations]
    return ops[ops.index(op_of(op)) + 1]


def defined_outside(v, body):
    """Whether the value `v` is made outside the block `body`."""
    if isinstance(v, BlockArgument):
        return v.owner != body
    return v.owner.operation.block != body


CASTS = ("arith.extf", "arith.truncf", "arith.sitofp", "arith.uitofp", "arith.fptosi",
         "arith.fptoui", "arith.extsi", "arith.extui", "arith.trunci")


def _lane_value(v):
    """The one element a lane broadcasts to make the vector `v`, a vector<1>; None where it is made otherwise."""
    o = producer(v)
    if o is None or o.name != "vector.broadcast" or not isinstance(o.operands[0].type, VectorType):
        return None
    return o.operands[0] if list(VectorType(o.operands[0].type).shape) == [1] else None


def build_vector_body(ops, width, env, provide=None, index_value=None, loc=None):
    """A linalg or reduction body re-built on vectors of `width`, returning what it yields; a lane's one value
    broadcast is cast before the broadcast, as one element."""

    def value_of(v):
        if v not in env:
            got = provide(v) if provide is not None else None
            env[v] = got if got is not None else vector.BroadcastOp(
                VectorType.get([width], v.type), v).result
        return env[v]

    for inner in ops:
        o = op_of(inner)
        if o.name in ("linalg.yield", "pytorchsim.yield"):
            return [value_of(v) for v in o.operands]
        if o.name == "linalg.index":
            env[o.results[0]] = index_value(IntegerAttr(o.attributes["dim"]).value)
            continue
        operands = [value_of(v) for v in o.operands]
        one = _lane_value(operands[0]) if o.name in CASTS else None
        new = Operation.create(
            o.name, results=[VectorType.get([width if one is None else 1], r.type) for r in o.results],
            operands=operands if one is None else [one], attributes=dict(o.attributes.items()), loc=loc)
        if one is not None:
            new = vector.BroadcastOp(VectorType.get([width], o.results[0].type), new.results[0])
        for old_r, new_r in zip(o.results, new.results):
            env[old_r] = new_r

def elementwise_generic(ins, out_elem, build, loc, shape=None, like=None,
                        maps=None):
    """An elementwise linalg.generic over `ins`, its body `build(*args)`."""
    ins = list(ins)
    multi = isinstance(out_elem, (list, tuple))
    outs = list(out_elem) if multi else [out_elem]
    shape = list(ShapedType(ins[0].type).shape) if shape is None else list(shape)
    ident = AffineMapAttr.get(AffineMap.get_identity(len(shape)))
    par = parallel_iterator()
    if like is not None:
        axes = {"indexing_maps": like.attributes["indexing_maps"],
                "iterator_types": like.attributes["iterator_types"]}
    else:
        axes = {"indexing_maps": ArrayAttr.get(
                    [ident] * (len(ins) + len(outs)) if maps is None
                    else list(maps)),
                "iterator_types": ArrayAttr.get([par] * len(shape))}
    enc = next((RankedTensorType(r.type).encoding for r in (like.results if like is not None else [])
                if isinstance(r.type, RankedTensorType) and list(RankedTensorType(r.type).shape) == shape
                and RankedTensorType(r.type).encoding is not None), None)
    if enc is None:
        enc = next((RankedTensorType(v.type).encoding for v in ins
                    if isinstance(v.type, RankedTensorType) and list(RankedTensorType(v.type).shape) == shape
                    and RankedTensorType(v.type).encoding is not None), None)
    types = [RankedTensorType.get(shape, e, enc) for e in outs]
    empties = [Operation.create("tensor.empty", results=[ty]).results[0] for ty in types]
    gen = Operation.create(
        "linalg.generic",
        results=types,
        operands=ins + empties,
        attributes=dict(axes, operandSegmentSizes=DenseI32ArrayAttr.get(
            [len(ins), len(outs)])),
        regions=1, loc=loc)
    blk = gen.regions[0].blocks.append(
        *[ShapedType(v.type).element_type for v in ins], *outs)
    with InsertionPoint(blk):
        got = build(*list(blk.arguments)[:len(ins)])
        linalg.YieldOp(list(got) if multi else [got])
    return list(gen.results) if multi else gen.results[0]


GATHER_PTR, GATHER_OFF, GATHER_MASK, GATHER_OTHER = 0, 1, 2, 3
GS_STRIDE_SEG, GS_OFFSET_SEG, GS_SHAPE_SEG = 2, 3, 4
GS_MASK_SEG, GS_BASE_SEG = 5, 6


def transfer_read(vec_ty, source, indices, padding, in_bounds=False):
    """A `vector.transfer_read` of `vec_ty` at `indices`, padded with `padding`; `in_bounds` when the
    caller has shown the read never leaves `source`, so the lowering needs no bounds check."""
    src_rank = len(ir.MemRefType(source.type).shape)
    vec_rank = len(ir.VectorType(vec_ty).shape)
    perm = ir.AffineMap.get_minor_identity(src_rank, vec_rank)
    return vector.TransferReadOp(vec_ty, source, list(indices), perm, padding,
                                 [in_bounds] * vec_rank).result


def transfer_write(value, dest, indices, in_bounds=False, mask=None):
    """A `vector.transfer_write` of `value` at `indices`; `in_bounds` as transfer_read's, and only
    the elements `mask` holds true are written when it is given."""
    dst_rank = len(ir.MemRefType(dest.type).shape)
    vec_rank = len(ir.VectorType(value.type).shape)
    perm = ir.AffineMap.get_minor_identity(dst_rank, vec_rank)
    return vector.TransferWriteOp(None, value, dest, list(indices), perm, [in_bounds] * vec_rank,
                                  mask=mask)


def build_trip_loop(body_ip, trips):
    """One `affine.for 0 to trips` with its terminator in place, and the insertion point moved
    INSIDE it: (induction variable, that point) -- gemm's three nests and the gathering trip's
    passes."""
    with body_ip:
        lp = affine.AffineForOp(0, trips, 1)
    with ir.InsertionPoint(lp.body):
        affine.AffineYieldOp([])
    return lp.induction_variable, ir.InsertionPoint.at_block_terminator(lp.body)


def build_serial_loop(body_ip, trips):
    """build_trip_loop's, of trips that each read what the one before wrote: an scf.for, which stays a loop where every
    affine.for of a unit is unrolled, as XLA's does. `trips` is a number or an index value."""
    from mlir.dialects import scf
    with body_ip:
        lp = scf.ForOp(*(const_index(v) if isinstance(v, int) else v for v in (0, trips, 1)))
    with ir.InsertionPoint(lp.body):
        scf.YieldOp([])
    return lp.induction_variable, ir.InsertionPoint.at_block_terminator(lp.body)


def clone_ops(ops, mapping, ip):
    """Each of `ops` cloned at `ip`, in order, reading `mapping`'s values for the ones it names
    (its regions too); each clone's results join `mapping` for the ops after it."""
    for o in ops:
        new = o.clone(ip).operation
        for x in [new] + walk(new) if len(new.regions) else (new,):
            for k, v in enumerate(list(x.operands)):
                if v in mapping:
                    x.operands[k] = mapping[v]
        mapping.update(zip(o.results, new.results))


def peel_last_iteration(loop):
    """The last iteration of `loop`, of constant bounds, as ops after it: {a value of the body: that of the iteration}."""
    trips, block = trip_count(loop), loop.regions[0].blocks[0]
    if not trips:
        return {}
    lower, _, step = loop_bounds(loop)
    ops, results = [o.operation for o in block.operations], list(loop.results)
    following = [o.operation for o in loop.block.operations]
    ip = InsertionPoint(following[following.index(loop) + 1])
    uses = [(op_of(u.owner), u.operand_number, k) for k, r in enumerate(results) for u in r.uses]
    ty = loop.operands[0].type
    with ip, loop.location:
        last = arith.ConstantOp(ty, IntegerAttr.get(ty, lower + (trips - 1) * step)).result
    values = dict(zip(block.arguments, [last, *results]))
    clone_ops(ops[:-1], values, ip)
    for owner, n, k in uses:
        owner.operands[n] = values.get(ops[-1].operands[k], ops[-1].operands[k])
    with InsertionPoint(loop), loop.location:
        loop.operands[1] = arith.ConstantOp(ty, IntegerAttr.get(ty, lower + (trips - 1) * step)).result
    return values


def const_int(v):
    """`v` itself when it is a python int, else its value when an `arith.constant` integer defines it, else None."""
    if isinstance(v, int):
        return v
    p = producer(v)
    if p is None or p.name != "arith.constant":
        return None
    try:
        return IntegerAttr(p.attributes["value"]).value
    except ValueError:
        return None


def value_range(v, leaf=lambda v: (-math.inf, math.inf)):
    """(least, most) of the integers `v`, a value or a vector, holds, an infinity where nothing says. `leaf`: the same
    of a value this reads no further: none of arith's constants, sums, differences, products, casts and extremes, and no
    vector made of others' elements."""
    o = producer(v)
    if o is None:
        return leaf(v)
    if o.name == "arith.constant":
        if (c := const_int(v)) is not None:
            return c, c
        if not isinstance(v.type, ir.VectorType) or not isinstance(v.type.element_type, (ir.IndexType, ir.IntegerType)):
            return leaf(v)
        held = [int(x) for x in ir.DenseIntElementsAttr(o.attributes["value"])]
        return min(held), max(held)
    if o.name in _SAME_INTEGERS:
        return functools.reduce(_hull, (value_range(x, leaf) for x in o.operands))
    if o.name in _MAY_WRAP:
        ranges, ends = [value_range(x, leaf) for x in o.operands], _MAY_WRAP[o.name]
        (least, most), limits = _limits(v), [_limits(x) for x in o.operands]
        low, high = ends(*((max(a, c), min(b, d)) for (a, b), (c, d) in zip(ranges, limits)))
        return ends(*ranges) if least <= low and high <= most else (-math.inf, math.inf)
    if o.name in ("arith.minsi", "arith.maxsi"):
        (a, b), (c, d) = (value_range(x, leaf) for x in o.operands)
        pick = min if o.name == "arith.minsi" else max
        return pick(a, c), pick(b, d)
    return leaf(v)


_SAME_INTEGERS = ("arith.extsi", "vector.broadcast", "vector.shuffle", "llvm.intr.vector.extract")


def _product(x, y):
    if math.inf in map(abs, (*x, *y)):
        return -math.inf, math.inf
    ends = [a * b for a in x for b in y]
    return min(ends), max(ends)


_MAY_WRAP = {"arith.addi": lambda x, y: (x[0] + y[0], x[1] + y[1]), "arith.subi": lambda x, y: (x[0] - y[1], x[1] - y[0]),
             "arith.muli": _product, "arith.trunci": lambda x: x, "arith.index_cast": lambda x: x}
"""{op: the range of its exact result, of its operands' ranges}: what does not fit the result's type wraps, and may be
any value of it."""


def _limits(v):
    """(least, most) the type of the integers `v` holds; an index is 64 bits."""
    of = getattr(v.type, "element_type", v.type)
    top = 1 << (64 if isinstance(of, ir.IndexType) else ir.IntegerType(of).width) - 1
    return -top, top - 1


def _hull(a, b):
    return min(a[0], b[0]), max(a[1], b[1])


def linear(v, memo, casts=False):
    """`v` as ({leaf: coefficient}, constant) over arith's integer add, sub and multiply by a constant, and with `casts`
    over its signed casts; any other value is a leaf of its own."""
    if v in memo:
        return memo[v]
    c = const_int(v)
    got = ({}, c) if c is not None else None
    owner = v.owner if got is None and not isinstance(v, BlockArgument) else None
    name = owner.name if isinstance(owner, (Operation, ir.OpView)) else None
    if name in ("arith.addi", "arith.subi"):
        a, b = (linear(x, memo, casts) for x in owner.operands)
        got = add_linear(a, b, 1 if name == "arith.addi" else -1)
    elif name == "arith.muli":
        a, b = (linear(x, memo, casts) for x in owner.operands)
        if not a[0] or not b[0]:
            form, k = (a, b[1]) if not b[0] else (b, a[1])
            got = add_linear(({}, 0), form, k)
    elif casts and name in ("arith.index_cast", "arith.extsi"):
        got = linear(owner.operands[0], memo, casts)
    if got is None:
        got = ({v: 1}, 0)
    memo[v] = got
    return got


def add_linear(form, other, times=1):
    """The sum of `form` and `times` times `other`, two of linear()'s."""
    terms = dict(form[0])
    for v, k in other[0].items():
        terms[v] = terms.get(v, 0) + times * k
    return {v: k for v, k in terms.items() if k}, form[1] + times * other[1]


def eval_affine(e, dims, syms):
    """The value of affine expression `e` at these dim and symbol values."""
    if isinstance(e, ir.AffineConstantExpr):
        return e.value
    if isinstance(e, ir.AffineDimExpr):
        return dims[e.position]
    if isinstance(e, ir.AffineSymbolExpr):
        return syms[e.position]
    for kind, f in ((ir.AffineAddExpr, lambda x, y: x + y), (ir.AffineMulExpr, lambda x, y: x * y),
                    (ir.AffineModExpr, lambda x, y: x % y),
                    (ir.AffineFloorDivExpr, lambda x, y: x // y),
                    (ir.AffineCeilDivExpr, lambda x, y: -(-x // y))):
        if isinstance(e, kind):
            return f(eval_affine(e.lhs, dims, syms), eval_affine(e.rhs, dims, syms))
    raise ValueError(f"an affine expression of no known kind: {e}")


def _affine_bound(m, operands):
    """The value a one-result bound map names, when that result is a constant or a constant
    dim/symbol operand; None for any other map, so no map is read as its first operand."""
    if len(m.results) != 1:
        return None
    e = m.results[0]
    if isinstance(e, ir.AffineConstantExpr):
        return e.value
    if isinstance(e, ir.AffineDimExpr):
        return const_int(operands[e.position])
    if isinstance(e, ir.AffineSymbolExpr):
        return const_int(operands[m.n_dims + e.position])
    return None


def loop_bounds(loop):
    """(start, end, step) of an `scf.for` / `affine.for`, each an int or None where it is not a
    constant; None for any other op. The one reading of a loop's bounds."""
    o = op_of(loop)
    if o.name == "scf.for":
        ops = list(o.operands)
        return tuple(const_int(v) for v in ops[:3]) if len(ops) >= 3 else None
    if o.name != "affine.for":
        return None
    ops, n_lb = list(o.operands), int(o.attributes["operandSegmentSizes"][0])
    n_ub = int(o.attributes["operandSegmentSizes"][1])
    lb, ub = (ir.AffineMapAttr(o.attributes[n]).value for n in ("lowerBoundMap", "upperBoundMap"))
    return (_affine_bound(lb, ops[:n_lb]), _affine_bound(ub, ops[n_lb:n_lb + n_ub]),
            ir.IntegerAttr(o.attributes["step"]).value)


NUM_STAGES = "tt.num_stages"


def trip_count(loop):
    """How many trips `loop` makes, when its bounds are constants; else None."""
    b = loop_bounds(loop)
    if b is None or any(x is None for x in b) or b[2] <= 0:
        return None
    return max(0, -(-(b[1] - b[0]) // b[2]))


def get_num_stages(loop):
    """The trips of `loop` the kernel states are in flight at once (tl.range(..., num_stages=)), 1 none ahead; None where
    it states none."""
    return max(IntegerAttr(loop.attributes[NUM_STAGES]).value, 1) if NUM_STAGES in loop.attributes else None


def inherit_num_stages(func):
    """Each loop of `func` that states no num_stages states that of the loop around it, if any: the one around may be
    taken apart before get_num_stages is asked."""
    for loop in walk(func, "scf.for"):
        for inner in walk(loop, "scf.for") if NUM_STAGES in loop.attributes else ():
            if NUM_STAGES not in inner.attributes:
                inner.attributes[NUM_STAGES] = loop.attributes[NUM_STAGES]


def ops_held(module):
    """The name of every op under `module` -- what a pass's MARKERS, op names all, are read
    against: a pass has work in a module that holds one of them."""
    return set(native().op_names(module.operation))


def write_atomic(out_path, text):
    """`text` into `out_path` through a temporary file beside it, so no reader sees it half written."""
    import os
    import tempfile
    d = os.path.dirname(os.path.abspath(out_path)) or "."
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, out_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _ir():
    return ir


def i32(v):
    """`i32` IntegerAttr for `v` (uses the active MLIR context)."""
    ir = _ir()
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), int(v))


def i64_array(vals):
    """ArrayAttr of `i64` IntegerAttrs for `vals`."""
    ir = _ir()
    i = ir.IntegerType.get_signless(64)
    return ir.ArrayAttr.get([ir.IntegerAttr.get(i, int(v)) for v in vals])


def str_attr(v):
    """StringAttr of `str(v)`."""
    ir = _ir()
    return ir.StringAttr.get(str(v))


def _attrs(op):
    return getattr(op, "operation", op).attributes


def attr_int(op, key):
    """Integer value of `op`'s `key` attribute, or None if absent."""
    ir = _ir()
    a = _attrs(op)
    return ir.IntegerAttr(a[key]).value if key in a else None


def attr_i64_array(op, key, default=None):
    """`op`'s `key` integer array as a Python list, or `default` if absent (pass `default=[]` for
    the "missing -> empty" convention)."""
    a = _attrs(op)
    return int_array(a[key]) if key in a else default
