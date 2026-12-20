"""togsim-lower-runtime-attributes: every runtime attribute record as the TOG has it -- a scalar or element a
togsim.attribute_read, an array or index nothing -- and the gathers paired with the index record before them."""
from ...dialect import togsim as ts
from .tog_builder import _find_kernel, ir


def _pop_records(module):
    """Every runtime attribute record as the TOG has it -- a scalar or element a togsim.attribute_read, an array
    or index nothing; returns {transfer: (id, trips, rank)} for each gather the nearest index record before it
    names, by the gather's index buffer, not written between them."""
    from ..target_independent.mark_runtime_attributes import (
        ELEMENT, INDEX, SCALAR, TABLE_STAMP, attribute_table, verify_table, gather_pairs, records)
    recs = records(module)
    if recs:
        table = attribute_table(recs)
        verify_table(module, [table[k] for k in sorted(table)], "togsim lower-runtime-attributes")
        del module.operation.attributes[TABLE_STAMP]
    ranks, entries = {}, {}
    for o in recs:
        rec = o.opview
        i, rank = rec.id.value, rec.rank.value
        if ranks.setdefault(i, rank) != rank:
            raise RuntimeError(f"runtime attribute {i} is recorded at ranks {ranks[i]} and {rank}")
        if o.name in (SCALAR, ELEMENT):
            with ir.InsertionPoint(o), o.location:
                read = ir.Operation.create(ts.ATTRIBUTE, results=[o.results[0].type],
                                           operands=list(o.operands)[1:],
                                           attributes={"id": o.attributes["id"], "rank": o.attributes["rank"]})
            o.results[0].replace_all_uses_with(read.results[0])
        if o.name == INDEX:
            entries[o] = (i, list(rec.indices), rank)
    gathers = {x: entries[g] for x, g in gather_pairs(recs).items()}
    for o in records(module):
        o.erase()
    if sorted(ranks) != list(range(len(ranks))):
        raise RuntimeError(f"runtime attribute ids {sorted(ranks)} are not 0..{len(ranks) - 1}")
    _find_kernel(module).operation.attributes[ts.ATTR_RUNTIME_ATTRIBUTES] = ir.DenseI32ArrayAttr.get(
        [ranks[i] for i in sorted(ranks)])
    return gathers


def run(module, state, **_):
    state.gathers = _pop_records(module)
