"""host-lower-bank-view: a host has no banks, so what reads or writes a pytorchsim.bank_view does it in a tile of the
view's own shape: copied from the view's source before each op that uses it, and back after one that writes it."""
from math import prod

from mlir.dialects import arith, memref
from mlir.ir import InsertionPoint, MemRefType

from ....dialect.pytorchsim import BankViewOp, is_bank_view
from ....support.bank_layout import bank_layout, build_a_scratchpad_alloc
from ....support.ir_utils import funcs, is_view, op_of, walk, writes_through_this_operand
from ....support.passes import pass_name
from . import tiles as tl

NAME = pass_name(__name__)
MARKERS = (BankViewOp.OPERATION_NAME,)


def run(module, *, subtarget=None, **_):
    """Every bank view a tile."""
    for func in funcs(module):
        entry = func.operation.regions[0].blocks[0]
        for view in [o for o in walk(func.operation) if is_bank_view(o)]:
            _lower(func.operation, entry, view, subtarget.vector_lanes)


def _lower(func, entry, view, lanes):
    source, result = view.operands[0], view.results[0]
    users = {}          # an op of the body that holds a use: whether one of them writes
    for u in result.uses:
        o = op_of(u.owner)
        if is_view(o):
            raise NotImplementedError(f"{NAME}: a view of a bank view: {o}")
        writes = writes_through_this_operand(o, u)
        while o.block != entry:
            o = op_of(o.parent)
        users[o] = users.get(o, False) or writes
    ty = MemRefType(result.type)
    tile = build_a_scratchpad_alloc(func, ty.shape, ty.element_type)
    first = bank_layout(result)[1]
    for o, writes in users.items():
        with InsertionPoint(o), o.location:
            _copy(source, tile, first, lanes, into_tile=True)
        if writes:
            with InsertionPoint.after(o), o.location:
                _copy(source, tile, first, lanes, into_tile=False)
    result.replace_all_uses_with(tile)
    view.erase()


def _copy(source, tile, first, lanes, into_tile):
    """Each element of `tile` from (`into_tile`) or to the one of `source` that the same lane holds `first` further
    down."""
    shape = list(MemRefType(tile.type).shape)
    row = prod(shape[1:])

    def at(lane, depth, shape):
        lane_row, *rest = tl.delinear(depth, shape)
        return [arith.AddIOp(arith.MulIOp(lane_row, tl.cst(lanes)).result, lane).result] + rest

    def move(ivs, _):
        lane, depth = ivs
        there = at(lane, arith.AddIOp(depth, tl.cst(first)).result, list(MemRefType(source.type).shape))
        here = at(lane, depth, shape)
        if into_tile:
            memref.StoreOp(memref.LoadOp(source, there).result, tile, here)
        else:
            memref.StoreOp(memref.LoadOp(tile, here).result, source, there)
        return []
    tl.loops([lanes, shape[0] // lanes * row], move)
