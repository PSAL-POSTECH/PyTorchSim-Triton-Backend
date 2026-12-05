"""convert-spad-to-host-memory: the scratchpad as plain memory. Every access through a scratchpad view becomes an
access of the flat global that holds every lane's bank (spad.py): at the bank offset the view's type states, in
the bank of the lane its loop runs (lane_loops.py) or lane 0 for a scalar access, as the machine does. The views
and the scratchpad globals are then gone."""
from mlir.dialects import arith, memref, vector
from mlir.ir import (
    AffineMap, AffineMapAttr, IndexType, InsertionPoint, MemRefType, Operation, VectorType)

from ...passes import pass_name
from ...passes.utils.bank_layout import in_scratchpad
from ...passes.utils.ir_utils import elem_bits, walk
from . import lane_loops, spad

NAME = pass_name(__name__)

_VECTOR_ACCESS = ("affine.vector_load", "affine.vector_store", "vector.transfer_read", "vector.transfer_write",
                  "vector.load", "vector.store")
_SCALAR_ACCESS = ("memref.load", "memref.store", "affine.load", "affine.store")
_STRIDED = ("pytorchsim.strided_load", "pytorchsim.strided_store")
_VIEWS = ("pytorchsim_tpu.vpu.packed_view", "memref.reinterpret_cast", "memref.subview", "memref.collapse_shape", "memref.expand_shape",
          "memref.cast", "memref.reshape", "pytorchsim.bank_view", "memref.get_global", "builtin.unrealized_conversion_cast")


def _lane(op):
    """The induction variable of the loop over the lanes `op` runs in, or None."""
    p = getattr(op.parent, "operation", op.parent)
    while p is not None:
        if lane_loops.LANE in p.attributes:
            return p.regions[0].blocks[0].arguments[0]
        p = getattr(p.parent, "operation", p.parent)
    return None


def _indices(op, first, memref_value):
    """The index values `op` accesses, from operand `first` on: an affine access applies its map."""
    rest = list(op.operands)[first:]
    if not op.name.startswith("affine."):
        return rest[:MemRefType(memref_value.type).rank]
    m = AffineMapAttr(op.attributes["map"]).value
    dims, syms = rest[:m.n_dims], rest[m.n_dims:]
    return [Operation.create("affine.apply", results=[IndexType.get()], operands=dims + syms, attributes={
        "map": AffineMapAttr.get(AffineMap.get(m.n_dims, m.n_symbols, [e]))}).results[0] for e in m.results]


def _where(module, vectorlane, op, mem, indices):
    """(flat global of `mem`'s buffer, the index in it of element `indices` of `mem`, in the lane `op` runs in, the
    buffer's elements one element of `mem` takes): a view of other elements (vpu.packed_view: words over bf16) is
    addressed in the buffer's own."""
    flat, bank, root = spad.flat_ref(module, spad.root_global(mem), vectorlane)
    view = MemRefType(mem.type).element_type
    ratio = elem_bits(view) // elem_bits(root)
    if ratio < 1 or elem_bits(view) % elem_bits(root):
        raise NotImplementedError(f"{NAME}: a view of {view} over a buffer of {root}")
    at = spad.bank_offset(mem, indices)
    if ratio != 1:
        at = arith.MulIOp(at, spad.cst(ratio)).result
    return flat, spad.lane_offset(at, _lane(op), bank), ratio, root


def _flat_vector(vt):
    from math import prod
    return VectorType.get([prod(vt.shape)], vt.element_type)


def _rewrite_vector(module, lanes, op):
    n = op.name
    store = n.endswith(("store", "write"))
    mem_at = (1 if store else 0) if n != "vector.transfer_write" else 1
    mem = op.operands[mem_at]
    if not in_scratchpad(mem.type):
        return False
    if n.startswith("vector.transfer") and (len(list(op.operands)) != mem_at + 1 + MemRefType(mem.type).rank + (0 if store else 1)
                                            or "mask" in op.attributes):
        raise NotImplementedError(f"{NAME}: a masked or windowed transfer: {op}")
    with InsertionPoint(op):
        flat, at, ratio, root = _where(module, lanes, op, mem, _indices(op, mem_at + 1, mem))
        if store:
            value = op.operands[0]
            flat_ty = _flat_vector(VectorType(value.type))
            if flat_ty != value.type:
                value = vector.ShapeCastOp(flat_ty, value).result
            if ratio != 1:
                value = vector.BitCastOp(VectorType.get([flat_ty.shape[0] * ratio], root), value).result
            vector.StoreOp(value, flat, [at])
        else:
            vt = VectorType(op.results[0].type)
            flat_ty = _flat_vector(vt)
            got = vector.LoadOp(VectorType.get([flat_ty.shape[0] * ratio], root), flat, [at]).result
            if ratio != 1:
                got = vector.BitCastOp(flat_ty, got).result
            if flat_ty != vt:
                got = vector.ShapeCastOp(vt, got).result
            op.results[0].replace_all_uses_with(got)
    op.erase()
    return True


def _rewrite_scalar(module, lanes, op):
    n = op.name
    store = n.endswith("store")
    mem = op.operands[1 if store else 0]
    if not in_scratchpad(mem.type):
        return False
    with InsertionPoint(op):
        flat, at, ratio, _ = _where(module, lanes, op, mem, _indices(op, 2 if store else 1, mem))
        if ratio != 1:
            raise NotImplementedError(f"{NAME}: a scalar access through a view of other elements: {op}")
        if store:
            memref.StoreOp(op.operands[0], flat, [at])
        else:
            op.results[0].replace_all_uses_with(memref.LoadOp(flat, [at]).result)
    op.erase()
    return True


def _rewrite_strided(module, lanes, op):
    store = op.name.endswith("store")
    at_mem = 1 if store else 0
    mem = op.operands[at_mem]
    if not in_scratchpad(mem.type):
        return False
    with InsertionPoint(op):
        flat, at, ratio, _ = _where(module, lanes, op, mem, list(op.operands)[at_mem + 1:])
        if ratio != 1:
            raise NotImplementedError(f"{NAME}: a strided access through a view of other elements: {op}")
        new = Operation.create(op.name, results=[r.type for r in op.results],
                               operands=([op.operands[0]] if store else []) + [flat, at],
                               attributes={a.name: a.attr for a in (op.attributes[i] for i in range(len(op.attributes)))})
    for r, v in zip(op.results, new.results):
        r.replace_all_uses_with(v)
    op.erase()
    return True


def run(module, vectorlane=None, **_):
    """Every access through a scratchpad view as an access of the flat global; the views and globals dropped;
    refused where something else still names the scratchpad."""
    if vectorlane is None:
        raise ValueError(f"{NAME} needs the lane count: pass vectorlane=machine.VECTORLANE_SIZE.")
    for op in [o for o in walk(module.operation) if o.name == "pytorchsim.lane_id"]:
        _lane_id(op)
    for op in walk(module.operation):
        if op.name in _VECTOR_ACCESS:
            _rewrite_vector(module, vectorlane, op)
        elif op.name in _SCALAR_ACCESS:
            _rewrite_scalar(module, vectorlane, op)
        elif op.name in _STRIDED:
            _rewrite_strided(module, vectorlane, op)
    _record_bytes(module, vectorlane)
    _drop_views(module)


SPAD_BYTES = "pytorchsim.spad_bytes_per_lane"
"""The module attribute (a decimal string) stating the bytes of each lane's bank the scratchpad globals hold."""


def _record_bytes(module, vectorlane):
    from mlir.ir import StringAttr, TypeAttr
    from ...passes.utils.ir_utils import elem_bytes
    total = 0
    for o in [x.operation for x in module.operation.regions[0].blocks[0].operations]:
        if o.name == "memref.global" and in_scratchpad(TypeAttr(o.attributes["type"]).value):
            _, _, bank, elem = spad.flat_global(module, StringAttr(o.attributes["sym_name"]).value, vectorlane)
            total += bank * elem_bytes(elem)
    module.operation.attributes[SPAD_BYTES] = StringAttr.get(str(total))


def _lane_id(op):
    """The lane a loop over the lanes runs in, in every element."""
    from mlir.ir import IntegerType
    vt = VectorType(op.results[0].type)
    with InsertionPoint(op), op.location:
        lane = _lane(op)
        one = arith.IndexCastOp(vt.element_type, lane).result
        wide = vector.BroadcastOp(vt, one).result
    op.results[0].replace_all_uses_with(wide)
    op.erase()


def _drop_views(module):
    from mlir.ir import MemRefType, TypeAttr
    top = module.operation.regions[0].blocks[0]
    while True:
        dead = [o for o in walk(module.operation)
                if o.name in _VIEWS and not any(True for r in o.results for _ in r.uses)
                and any(in_scratchpad(r.type) for r in o.results)]
        if not dead:
            break
        for o in reversed(dead):
            o.erase()
    left = [o for o in walk(module.operation)
            if any(in_scratchpad(v.type) for v in list(o.operands) + list(o.results))]
    if left:
        names = sorted({o.name for o in left})
        raise RuntimeError(f"{NAME}: {len(left)} op(s) still name the scratchpad: {names}. First of the last kind: "
                           f"{[o for o in left if o.name == names[-1]][0]}")
    for o in [x.operation for x in top.operations]:
        if o.name == "memref.global" and in_scratchpad(TypeAttr(o.attributes["type"]).value):
            o.erase()
