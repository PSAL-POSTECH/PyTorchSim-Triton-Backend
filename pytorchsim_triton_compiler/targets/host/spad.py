"""The scratchpad on the host: every lane's bank of a scratchpad global laid out one after the other in one plain
global (lane l's bank at l * bank elements), and where an element of a view of it sits in that global."""
from mlir.dialects import arith, memref
from mlir.ir import (
    FlatSymbolRefAttr, InsertionPoint, IntegerAttr, IntegerType, MemRefType, Operation, StringAttr, TypeAttr,
    UnitAttr, DenseElementsAttr, RankedTensorType, FloatType)

from ...dialect.pytorchsim import view_root
from ...passes.utils.bank_layout import in_scratchpad, lanes_of_shape, need_per_lane
from ...passes.utils.ir_utils import is_get_global, op_of, strides_and_offset

SUFFIX = "_lanes"


class SpadNotHostable(Exception):
    """A scratchpad access or buffer the host has no plain memory for."""


def root_global(value):
    """The `memref.global` name of the scratchpad buffer `value` is a view of."""
    root = view_root(value)
    owner = op_of(getattr(root, "owner", None))
    if owner is None or not hasattr(owner, "opview") or not is_get_global(owner):
        raise SpadNotHostable(f"a scratchpad value whose buffer is no global's: {value}")
    return FlatSymbolRefAttr(owner.attributes["name"]).value


def _global_op(module, name):
    for o in module.operation.regions[0].blocks[0].operations:
        o = o.operation
        if o.name == "memref.global" and StringAttr(o.attributes["sym_name"]).value == name:
            return o
    raise SpadNotHostable(f"no global {name} in the module")


def flat_global(module, name, vectorlane):
    """(the symbol, its memref type, the elements one lane's bank holds, the element type) of the plain
    global that holds every lane's bank of scratchpad global `name`; made once, at the module's top."""
    og = _global_op(module, name)
    ty = MemRefType(TypeAttr(og.attributes["type"]).value)
    shape = list(ty.shape)
    numel = 1
    for d in shape:
        numel *= d
    bank = need_per_lane(numel, lanes_of_shape(shape), vectorlane)
    sym = name + SUFFIX
    flat = MemRefType.get([bank * vectorlane], ty.element_type)
    top = module.operation.regions[0].blocks[0]
    if not any(o.operation.name == "memref.global" and StringAttr(o.operation.attributes["sym_name"]).value == sym
               for o in top.operations):
        elem = ty.element_type
        with InsertionPoint.at_block_begin(top):
            zero = (DenseElementsAttr.get_splat(RankedTensorType.get(flat.shape, elem),
                                                _zero(elem)))
            Operation.create("memref.global", results=[], operands=[], attributes={
                "sym_name": StringAttr.get(sym), "sym_visibility": StringAttr.get("private"),
                "type": TypeAttr.get(flat), "initial_value": zero})
    return sym, flat, bank, ty.element_type


def _zero(elem):
    from mlir.ir import FloatAttr
    if isinstance(elem, IntegerType):
        return IntegerAttr.get(elem, 0)
    if isinstance(elem, FloatType):
        return FloatAttr.get(elem, 0.0)
    raise SpadNotHostable(f"a scratchpad buffer of {elem} elements has no zero here")


def flat_ref(module, name, vectorlane):
    """(`memref.get_global` of the flat global of `name` at the insertion point, bank elements, element type)."""
    sym, flat, bank, elem = flat_global(module, name, vectorlane)
    return memref.GetGlobalOp(flat, sym).result, bank, elem


def layout(value):
    """(static strides, static offset) in elements of the view `value`, refused when its type states none."""
    so = strides_and_offset(value.type)
    from mlir.ir import ShapedType
    dyn = ShapedType.get_dynamic_stride_or_offset()
    if so is None or dyn in so[0] or so[1] == dyn:
        raise SpadNotHostable(f"a scratchpad view with no static layout: {value.type}")
    return so


def cst(n):
    from mlir.ir import IndexType
    return arith.ConstantOp(IndexType.get(), IntegerAttr.get(IndexType.get(), n)).result


def bank_offset(value, indices):
    """The element offset in its lane's bank of element `indices` of the view `value` (an index value)."""
    strides, off = layout(value)
    at = cst(off) if off or not indices else None
    for i, s in zip(indices, strides):
        term = i if s == 1 else arith.MulIOp(i, cst(s)).result
        at = term if at is None else arith.AddIOp(at, term).result
    return at if at is not None else cst(0)


def lane_offset(at, lane, bank):
    """`at`, an offset in a lane's bank, as an offset in the flat global: lane `lane` (an index value) first."""
    if lane is None:
        return at
    return arith.AddIOp(arith.MulIOp(lane, cst(bank)).result, at).result


LANE = "pytorchsim.lane_loop"
"""The attribute of vectorize's loop over the lanes: its induction variable is the lane the ops inside run in."""


def lane_of(op):
    """The induction variable of the lane loop `op` runs in, or None (outside one, an op runs in lane 0)."""
    p = getattr(op.parent, "operation", op.parent)
    while p is not None:
        if LANE in p.attributes:
            return p.regions[0].blocks[0].arguments[0]
        p = getattr(p.parent, "operation", p.parent)
    return None


def read_bank(module, source, lane, offset, vectorlane):
    """The element of scratchpad buffer `source` at element `offset` of lane `lane`'s bank (None: its one bank), read
    from the flat global that holds every lane's bank."""
    flat, bank, _ = flat_ref(module, root_global(source), vectorlane)
    return memref.LoadOp(flat, [lane_offset(offset, lane, bank)]).result
