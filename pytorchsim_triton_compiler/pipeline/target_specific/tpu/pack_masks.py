"""tpu-pack-masks: a scratchpad buffer that holds only masks holds them as the vector unit does, a bit an element.
bufferize gives every i1 buffer a byte an element, so each read of a mask loads eight times its bits and makes them
again (an and and a compare a register). Here a buffer whose every write is a mask widened to bytes and whose every
read is cut back to a mask is made an eighth as long, and each access moves the bits: a load of them is the mask.

A buffer keeps its bytes when anything else reads or writes it (a transfer, a scalar, a byte read as a number), or
when an access is not shown to start at a whole byte of bits and to move whole bytes."""
from math import gcd

MARKERS = ("arith.trunci",)

BITS = 8
_READS = ("affine.vector_load", "vector.transfer_read")
_WRITES = ("affine.vector_store", "vector.transfer_write")
_LOOPS = ("affine.for", "scf.for")


def _expr_factor(e, operands, n_dims):
    """The largest number known to divide affine expression `e` over `operands` (0: it is 0)."""
    import mlir.ir as ir
    if isinstance(e, ir.AffineConstantExpr):
        return abs(e.value)
    if isinstance(e, ir.AffineDimExpr):
        return _factor(operands[e.position])
    if isinstance(e, ir.AffineSymbolExpr):
        return _factor(operands[n_dims + e.position])
    if isinstance(e, (ir.AffineAddExpr, ir.AffineMulExpr)):
        a, b = (_expr_factor(x, operands, n_dims) for x in (e.lhs, e.rhs))
        return gcd(a, b) if isinstance(e, ir.AffineAddExpr) else a * b
    return 1


def _factor(v):
    """The largest number known to divide index `v` (0: it is 0): a constant's own, a loop counter's start and step's,
    and what sums and products of them keep."""
    import mlir.ir as ir
    from ....support.ir_utils import const_int, loop_bounds, op_of, producer
    c = const_int(v)
    if c is not None:
        return abs(c)
    if isinstance(v, ir.BlockArgument):
        loop = op_of(v.owner.owner)
        if loop.name not in _LOOPS or v.arg_number:
            return 1
        start, _, step = loop_bounds(loop)
        return 1 if start is None or step is None else gcd(start, step)
    p = producer(v)
    if p.name in ("arith.addi", "arith.subi"):
        return gcd(*map(_factor, p.operands))
    if p.name == "arith.muli":
        return _factor(p.operands[0]) * _factor(p.operands[1])
    if p.name == "affine.apply":
        m = ir.AffineMapAttr(p.attributes["map"]).value
        return _expr_factor(m.results[0], list(p.operands), m.n_dims)
    return 1


def _is_mask(v):
    import mlir.ir as ir
    return ir.VectorType(v.type).element_type == ir.IntegerType.get_signless(1)


def _widened(v):
    """The mask vector `v` holds as bytes, when it is one widened; else None."""
    import mlir.ir as ir
    from ....support.ir_utils import producer
    p = None if isinstance(v, ir.BlockArgument) else producer(v)
    return p.operands[0] if p is not None and p.name == "arith.extui" and _is_mask(p.operands[0]) else None


def _cuts(v):
    """The ops that cut the bytes `v` back to a mask, when nothing else reads it; else none."""
    from ....support.ir_utils import op_of
    cuts = [op_of(u.owner) for u in v.uses]
    return cuts if all(c.name == "arith.trunci" and _is_mask(c.results[0]) for c in cuts) else []


def _packs(op, at):
    """Whether `op`, whose operand `at` is a mask buffer, moves whole bytes of its bits from a whole byte on."""
    import mlir.ir as ir
    write = op.name in _WRITES
    if op.name not in _READS + _WRITES or at != write:
        return False
    value = op.operands[0] if write else op.results[0]
    if not isinstance(value.type, ir.VectorType):
        return False
    t, index = ir.VectorType(value.type), list(op.operands)[at + 1:]
    if t.rank != 1 or t.scalable or t.shape[0] % BITS or not (_widened(value) if write else _cuts(value)):
        return False
    if op.name.startswith("affine."):
        m = ir.AffineMapAttr(op.attributes["map"]).value
        return _expr_factor(m.results[-1], index, m.n_dims) % BITS == 0
    rank = ir.MemRefType(op.operands[at].type).rank
    if len(index) != rank + (not write):                    # a read's padding, and no mask
        return False
    whole = all(ir.BoolAttr(x).value for x in ir.ArrayAttr(op.attributes["in_bounds"]))
    along = ir.AffineMapAttr(op.attributes["permutation_map"]).value == ir.AffineMap.get_minor_identity(rank, 1)
    return whole and along and _factor(index[rank - 1]) % BITS == 0


def _packed_type(ty):
    """Buffer type `ty` with a bit where it has a byte along its last dim, or None when its rows are not whole bytes."""
    import mlir.ir as ir
    from ....support.ir_utils import strides_and_offset
    t, at = ir.MemRefType(ty), strides_and_offset(ty)
    if not t.has_static_shape or not t.rank or at is None or ir.ShapedType.get_dynamic_stride_or_offset() in (*at[0], at[1]):
        return None
    strides, offset = at
    if strides[-1] != 1 or any(x % BITS for x in (t.shape[-1], *strides[:-1], offset)):
        return None
    shape = [*t.shape[:-1], t.shape[-1] // BITS]
    if t == ir.MemRefType.get(t.shape, t.element_type, memory_space=t.memory_space):
        return ir.MemRefType.get(shape, t.element_type, memory_space=t.memory_space)
    layout = ir.StridedLayoutAttr.get(offset // BITS, [*(x // BITS for x in strides[:-1]), 1])
    return ir.MemRefType.get(shape, t.element_type, layout, t.memory_space)


def _accesses(buffer):
    """(the views of `buffer`, its accesses) when they are all this pass can pack and one reads it; else None."""
    from ....support.ir_utils import op_of
    views, accesses, todo = [], [], [buffer]
    while todo:
        b = todo.pop()
        if _packed_type(b.type) is None:
            return None
        for use in b.uses:
            op = op_of(use.owner)
            if op.name == "memref.reinterpret_cast" and len(op.operands) == 1:
                views.append(op)
                todo.append(op.results[0])
            elif _packs(op, use.operand_number):
                accesses.append(op)
            elif op.name != "memref.dealloc":
                return None
    return (views, accesses) if any(o.name in _READS for o in accesses) else None


def _pack_view(op):
    """View `op` over its buffer, now packed, as the same view of the bits."""
    import mlir.ir as ir
    from mlir.dialects import memref
    from ....support.ir_utils import strides_and_offset
    ty = _packed_type(op.results[0].type)
    strides, offset = strides_and_offset(ty)
    with ir.InsertionPoint(op), op.location:
        got = memref.ReinterpretCastOp(ty, op.operands[0], [], [], [], [offset], list(ty.shape), strides).result
    op.results[0].replace_all_uses_with(got)
    op.erase()


def _pack_access(op):
    """Access `op` moving its mask's bits: the widening or the cut gone, the last index in bytes of bits."""
    import mlir.ir as ir
    from mlir.dialects import affine, vector
    from ....support.ir_utils import producer, transfer_read, transfer_write
    write = op.name in _WRITES
    value, buffer, *index = op.operands if write else (op.results[0], *op.operands)
    bits = ir.VectorType.get([ir.VectorType(value.type).shape[0] // BITS], ir.IntegerType.get_signless(8))
    with ir.InsertionPoint(op), op.location:
        moved = [vector.BitCastOp(bits, _widened(value)).result] if write else []
        if op.name.startswith("affine."):
            m = ir.AffineMapAttr(op.attributes["map"]).value
            attributes = {a.name: a.attr for a in (op.attributes[k] for k in range(len(op.attributes)))}
            attributes["map"] = ir.AffineMapAttr.get(ir.AffineMap.get(m.n_dims, m.n_symbols, [
                *list(m.results)[:-1], ir.AffineExpr.get_floor_div(m.results[-1], BITS)]))
            got = ir.Operation.create(op.name, results=[] if write else [bits], operands=[*moved, buffer, *index],
                                      attributes=attributes).results
        else:
            last = ir.MemRefType(buffer.type).rank - 1
            eighth = ir.AffineMap.get(1, 0, [ir.AffineExpr.get_floor_div(ir.AffineDimExpr.get(0), BITS)])
            at = [*index[:last], affine.AffineApplyOp(eighth, [index[last]]).result]
            got = [transfer_write(*moved, buffer, at, True) if write else
                   transfer_read(bits, buffer, at, index[last + 1], True)]
    if write:
        wide = producer(value)
        op.erase()
        if not any(True for _ in wide.results[0].uses):
            wide.erase()
        return
    for cut in _cuts(value):
        with ir.InsertionPoint(cut), cut.location:
            cut.results[0].replace_all_uses_with(vector.BitCastOp(cut.results[0].type, got[0]).result)
        cut.erase()
    op.erase()


def run(module, **_):
    """Every mask buffer of `module` that can be packed, packed."""
    import mlir.ir as ir
    from ....support.ir_utils import walk
    byte = ir.IntegerType.get_signless(8)
    for alloc in [o for o in walk(module.operation) if o.name == "memref.alloc" and not len(o.operands)
                  and ir.MemRefType(o.results[0].type).element_type == byte]:
        found = _accesses(alloc.results[0])
        if found is None:
            continue
        alloc.results[0].set_type(_packed_type(alloc.results[0].type))
        for view in found[0]:
            _pack_view(view)
        for op in found[1]:
            _pack_access(op)
    return module
