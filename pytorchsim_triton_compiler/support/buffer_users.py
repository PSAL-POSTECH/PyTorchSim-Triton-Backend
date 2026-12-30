"""Who reads and who writes a buffer, by whatever name an op takes it: a view of it, any memref.get_global of a global,
and past the function's end, where a global's contents stay for the next kernel to read."""
from collections import namedtuple

import mlir.ir as ir

from .ir_utils import (
    is_get_global, is_view, op_of, producer, reads_through_this_operand, touches_data, view_source, walk,
    writes_through_this_operand)

Operand = namedtuple("Operand", "operand_number")
BufferUser = namedtuple("BufferUser", "op operand_number reads writes")


def buffer_root(v):
    """The buffer `v` names: a global by its symbol, else the value under its view ops -- an
    allocated buffer itself."""
    while True:
        p = producer(v)
        if is_get_global(p):
            return ("global", ir.FlatSymbolRefAttr(p.attributes["name"]).value)
        if p is None or not is_view(p):
            return v
        v = view_source(p)


def buffer_users(v):
    """The BufferUser of each operand by which an op may read or write `v`'s buffer (touches_data). A global outlives the
    function: its func.return reads it, by no operand."""
    names, out = [buffer_root(v)], []
    if isinstance(names[0], tuple):
        symbol, func = names[0][1], producer(v)
        while func.name != "func.func":
            func = func.parent
        names = [o.results[0] for o in walk(func) if is_get_global(o)
                 and ir.FlatSymbolRefAttr(o.attributes["name"]).value == symbol]
        end = list(func.regions[0].blocks[0].operations)[-1].operation
        out.append(BufferUser(end, None, True, False))
    while names:
        for use in names.pop().uses:
            o = op_of(use.owner)
            if is_view(o):
                names.extend(o.results)
            elif touches_data(o, use):
                out.append(BufferUser(o, use.operand_number, reads_through_this_operand(o, use),
                                      writes_through_this_operand(o, use)))
    return out
