"""host-erase-scratchpad-space: every memref type in the scratchpad's memory space is the same type without a memory
space (the globals, their get_globals, the views and the accesses' operands), and each scratchpad global holds
zeros, as a host global must hold a value. Nothing else changes: a scratchpad tile is plain memory of its shape."""
from mlir.ir import (
    DenseElementsAttr, FloatAttr, IntegerAttr, IntegerType, MemRefType, RankedTensorType, StringAttr, TypeAttr)

from ....support.bank_layout import in_scratchpad
from ....support.ir_utils import walk
from ....support.passes import pass_name

NAME = pass_name(__name__)


def _plain(ty):
    mt = MemRefType(ty)
    return MemRefType.get(list(mt.shape), mt.element_type, mt.layout, None)


def _zeros(ty):
    elem = ty.element_type
    zero = IntegerAttr.get(elem, 0) if isinstance(elem, IntegerType) else FloatAttr.get(elem, 0.0)
    return DenseElementsAttr.get_splat(RankedTensorType.get(list(ty.shape), elem), zero)


def run(module, **_):
    """Every scratchpad memref type as its plain one, in place."""
    for op in walk(module.operation):
        for r in op.results:
            if in_scratchpad(r.type):
                r.set_type(_plain(r.type))
        for region in op.regions:
            for block in region.blocks:
                for a in block.arguments:
                    if in_scratchpad(a.type):
                        a.set_type(_plain(a.type))
        if op.name == "memref.global" and in_scratchpad(TypeAttr(op.attributes["type"]).value):
            ty = _plain(TypeAttr(op.attributes["type"]).value)
            op.attributes["type"] = TypeAttr.get(ty)
            op.attributes["initial_value"] = _zeros(ty)
            op.attributes["sym_visibility"] = StringAttr.get("private")
