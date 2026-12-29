"""dependence_analysis.py -- the buffers each TOG node reads and writes."""
from ...dialect import pytorchsim
from ...dialect.pytorchsim import RECORD_ACCESS, RECORD_TRANSFER, is_load
from ...support.bank_layout import in_scratchpad, is_a_scratchpad_buffer
from ...support.ir_utils import ends_lifetime, is_memref
from .tog_builder import NOT_STATED, ir


def _carried_into(arg):
    block = arg.owner
    op = getattr(block, "owner", None)
    op = getattr(op, "operation", op)
    if op is None or not isinstance(op, ir.Operation):
        return None
    if op.name == "scf.while" and len(op.regions) > 1 and \
            any(b == block for b in op.regions[1].blocks):
        term = op.regions[0].blocks[0].operations[
            len(op.regions[0].blocks[0].operations) - 1]
        term = term.operation
        if term.name != "scf.condition":
            return None
        i = arg.arg_number + 1
        src = term.operands[i] if i < len(term.operands) else None
    else:
        i = arg.arg_number - (len(block.arguments) - len(op.operands))
        src = op.operands[i] if 0 <= i < len(op.operands) else None
    return src if src is not None and src.type == arg.type else None


_FOR_LOOPS = ("scf.for", "affine.for")


def _root(v, assumed=()):
    """The buffer (is_a_scratchpad_buffer) `v` names through views and a for loop's carried init,
    in its body and out of it; else the value it stops at. `assumed`: (block argument, root) pairs
    already resolved."""
    while True:
        if isinstance(v, ir.BlockArgument):
            got = [r for a, r in assumed if a == v]
            if got:
                return got[0]
            src = _carried_into(v)
            if src is None:
                return v
            root = _root(src, assumed)
            _refuse_another_buffer_carried_back(v, root, assumed)
            return root
        if is_a_scratchpad_buffer(v):
            return v
        loop = v.owner.operation
        if loop.name in _FOR_LOOPS:
            k = v.result_number
            arg = loop.regions[0].blocks[0].arguments[k + 1]
            root = _root(loop.operands[len(loop.operands) - len(loop.results) + k], assumed)
            _refuse_another_buffer_carried_back(arg, root, assumed)
            return root
        up = pytorchsim.view_root(v)
        if up == v:
            return v
        v = up


def _refuse_another_buffer_carried_back(arg, root, assumed):
    """A for loop's iter_arg that starts as one buffer is yielded back as that buffer, or the TOG
    would key every trip by the first one's."""
    block = arg.owner
    loop = getattr(block, "owner", None)
    loop = getattr(loop, "operation", loop)
    if loop is None or loop.name not in _FOR_LOOPS or arg.arg_number == 0:
        return
    term = block.operations[len(block.operations) - 1].operation
    k = arg.arg_number - 1
    if k >= len(term.operands) or not is_memref(term.operands[k]):
        return
    back = _root(term.operands[k], tuple(assumed) + ((arg, root),))
    if back != root:
        raise RuntimeError(f"dep_analysis: {loop.name} carries a scratchpad buffer in as one "
                           f"buffer and yields another back; the TOG keys a buffer per value")


def _in_function_signature(v):
    if not isinstance(v, ir.BlockArgument):
        return False
    op = getattr(v.owner, "owner", None)
    op = getattr(op, "operation", op)
    return op is not None and op.name == "func.func"


def buffer_of(memref_val):
    """The buffer `memref_val` names, as the TOG keys it: a global's symbol, or the value an op
    allocates it as; None for one of no buffer (DRAM, a function argument). A scratchpad value
    whose buffer cannot be found is refused, never keyed None."""
    root = _root(memref_val)
    if isinstance(root, ir.OpResult) and root.owner.operation.name == "memref.get_global":
        return ir.FlatSymbolRefAttr(root.owner.operation.attributes["name"]).value
    if is_a_scratchpad_buffer(root):
        return root
    if in_scratchpad(memref_val.type) and not _in_function_signature(root):
        raise RuntimeError(f"dep_analysis: a scratchpad value of {memref_val.type} reaches no "
                           f"buffer: its views and carried inits stop at a value no op allocates")
    return None


def _skips(op, mrefs):
    """Does `op` touch no data of the buffers it takes: it only ends their lives (ends_lifetime), or is a wait the TOG does
    not state?"""
    return NOT_STATED in op.operation.attributes or all(ends_lifetime(op, v) for v in mrefs)


_LOAD_OPS = {"vector.transfer_read", "affine.vector_load", "vector.load", "vector.maskedload",
             "memref.load", "affine.load"}
_STORE_OPS = {"vector.transfer_write", "affine.vector_store", "vector.store", "vector.maskedstore",
              "memref.store", "affine.store"}
_IGNORE_OPS = {"memref.extract_aligned_pointer_as_index",
               "scf.for", "scf.while", "affine.for", "scf.if",
               "scf.yield", "affine.yield", "scf.condition", "func.return"}


def _walk_compute_ops(cn):
    for top in cn.operations:
        stack = [top]
        while stack:
            op = stack.pop()
            yield op
            for region in op.operation.regions:
                for block in region.blocks:
                    stack.extend(block.operations)


def _rw_buffers_of_compute(cn):
    reads, writes, named = {}, {}, {}
    def of(v):
        if v not in named:
            named[v] = buffer_of(v)
        return named[v]
    def rd(v):
        b = of(v)
        if b is not None:
            reads.setdefault(b)
    def wr(v):
        b = of(v)
        if b is not None:
            writes.setdefault(b)
    for op in _walk_compute_ops(cn):
        if not pytorchsim.native().uses_memref(op.operation):
            continue
        mrefs = [v for v in op.operands if is_memref(v)]
        name = op.name
        if name in _LOAD_OPS:
            for v in mrefs:
                rd(v)
        elif name in _STORE_OPS:
            for v in mrefs:
                wr(v)
        elif name == "memref.copy":
            rd(mrefs[0])
            wr(mrefs[-1])
        elif name == RECORD_ACCESS:
            (rd if is_load(op) else wr)(mrefs[0])
        elif name == RECORD_TRANSFER:
            tx = op.operation.opview
            dram, sram = tx.dram, tx.sram
            if is_load(op):
                rd(dram)
                wr(sram)
            else:
                rd(sram)
                wr(dram)
        elif name.startswith("linalg."):
            for v in op.inputs:
                if is_memref(v):
                    rd(v)
            for v in op.outputs:
                if is_memref(v):
                    rd(v)
                    wr(v)
        elif name in _IGNORE_OPS or _skips(op, mrefs):
            continue
        else:
            raise RuntimeError(
                f"dep_analysis: unclassified memref op '{name}' in a compute node -- "
                f"it touches an SRAM buffer; classify it in _LOAD_OPS/_STORE_OPS")
    return list(reads), list(writes)


def compute_buffers(cn):
    """(read_buffers, write_buffers) for one compute node: the scratchpad buffers its ops touch."""
    return _rw_buffers_of_compute(cn)
