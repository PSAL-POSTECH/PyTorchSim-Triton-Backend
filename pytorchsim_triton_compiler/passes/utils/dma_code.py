"""dma_code: the ops a target wrote a module's DMA with, found from its DMA instructions alone: the instructions, the
stores into the descriptors they are configured from, and every op whose results only those ops use."""
from ...dialect.pytorchsim import is_memory_effect_free
from .ir_utils import walk


def dma_code(module, tgt):
    """The ops of the DMA `tgt` wrote in `module`, in program order, none of which an op outside them uses."""
    from mlir.ir import FlatSymbolRefAttr
    ops = walk(module.operation)
    found = {o for o in ops if tgt.is_dma_instruction(o)}
    if not found:
        return []
    names = set()
    for o in list(found):
        pending = [] if tgt.dma_descriptor(o) is None else [tgt.dma_descriptor(o)]
        while pending:
            d = _definer(pending.pop())
            if d is None:
                continue
            if d.name == "memref.get_global":
                names.add(FlatSymbolRefAttr(d.attributes["name"]).value)
            elif is_memory_effect_free(d):
                pending += list(d.operands)
    for o in ops:
        if o.name == "memref.store":
            d = _definer(o.operands[1])
            if d is not None and d.name == "memref.get_global" \
                    and FlatSymbolRefAttr(d.attributes["name"]).value in names:
                found.add(o)
    grown = True
    while grown:
        grown = False
        for o in list(found):
            for v in o.operands:
                d = _definer(v)
                if (d is not None and d not in found and not d.regions and len(d.results)
                        and is_memory_effect_free(d)
                        and all(u.owner.operation in found for r in d.results for u in r.uses)):
                    found.add(d)
                    grown = True
    return [o for o in ops if o in found]


def _definer(value):
    """The operation that defines `value`, None for a block argument."""
    from mlir.ir import OpResult
    return value.owner.operation if isinstance(value, OpResult) else None
