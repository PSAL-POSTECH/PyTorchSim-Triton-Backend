"""dependence_analysis.py -- the buffers each TOG node reads and writes."""
from ...dialect import pytorchsim
from ...dialect.pytorchsim import RECORD_ACCESS, RECORD_TRANSFER, is_load, ops_named
from ...support.bank_layout import USED_LANES, in_scratchpad, is_a_scratchpad_buffer
from ...support.carried_buffers import FOR_LOOPS, get_carried, get_inits, permutes
from ...support.descriptor import read_subview
from ...support.ir_utils import attr_i64_array, is_memref
from .tog_builder import ir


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


def _root(v, permuted, assumed=()):
    """The buffer (is_a_scratchpad_buffer) `v` names through views and a for loop's carried init,
    in its body and out of it; an iter_arg or result of a loop that hands its buffers on in turn is one of its own; else
    where it stops. `permuted`: permutes() per loop, good while no operand changes. `assumed`: known (arg, root)."""
    while True:
        if isinstance(v, ir.BlockArgument):
            got = [r for a, r in assumed if a == v]
            if got:
                return got[0]
            src = _carried_into(v)
            if src is None:
                return v
            root = _root(src, permuted, assumed)
            return v if _carries_another_buffer_back(v, root, permuted, assumed) else root
        if is_a_scratchpad_buffer(v):
            return v
        loop = v.owner.operation
        if loop.name in FOR_LOOPS:
            k = v.result_number
            arg = loop.regions[0].blocks[0].arguments[k + 1]
            root = _root(loop.operands[len(loop.operands) - len(loop.results) + k], permuted, assumed)
            return v if _carries_another_buffer_back(arg, root, permuted, assumed) else root
        up = pytorchsim.view_root(v)
        if up == v:
            return v
        v = up


def _carries_another_buffer_back(arg, root, permuted, assumed):
    """Whether a for loop's iter_arg that starts as buffer `root` is yielded back as another: the loop then has to
    hand on the buffers it was handed (permutes), or the TOG would key every trip by the first one's."""
    block = arg.owner
    loop = getattr(block, "owner", None)
    loop = getattr(loop, "operation", loop)
    if loop is None or loop.name not in FOR_LOOPS or arg.arg_number == 0:
        return False
    term = block.operations[len(block.operations) - 1].operation
    k = arg.arg_number - 1
    if k >= len(term.operands) or not is_memref(term.operands[k]):
        return False
    back = _root(term.operands[k], permuted, tuple(assumed) + ((arg, root),))
    if back != root and loop not in permuted:
        permuted[loop] = permutes(loop)
    if back != root and not permuted[loop]:
        raise RuntimeError(f"dep_analysis: {loop.name} carries a scratchpad buffer in as one "
                           f"buffer and yields another back; the TOG keys a buffer per value")
    return back != root


def _in_function_signature(v):
    if not isinstance(v, ir.BlockArgument):
        return False
    op = getattr(v.owner, "owner", None)
    op = getattr(op, "operation", op)
    return op is not None and op.name == "func.func"


def buffer_of(memref_val, permuted=None):
    """The buffer `memref_val` names, as the TOG keys it: a global's symbol, or the value an op
    allocates it as; None for one of no buffer (DRAM, a function argument). A scratchpad value
    whose buffer cannot be found is refused, never keyed None. `permuted`: _root's, for calls with no change between."""
    root = _root(memref_val, {} if permuted is None else permuted)
    if isinstance(root, ir.OpResult) and root.owner.operation.name == "memref.get_global":
        return ir.FlatSymbolRefAttr(root.owner.operation.attributes["name"]).value
    if is_a_scratchpad_buffer(root) or in_scratchpad(root.type) and get_carried(root) is not None:
        return root
    if in_scratchpad(memref_val.type) and not _in_function_signature(root):
        raise RuntimeError(f"dep_analysis: a scratchpad value of {memref_val.type} reaches no "
                           f"buffer: its views and carried inits stop at a value no op allocates")
    return None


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


def lane_parts(block):
    """{buffer: the lanes (first, past the last) of each load} of the tiles that the transfers of `block` load by lanes
    alone, each some of them: tiles of one lane round, of which an element of axis 0 is one lane's. One that a loop
    hands on goes by its loop's names (ts.ATTR_CARRIED_BUFS): it is left out."""
    from ...contract.machine import VECTORLANE_SIZE
    parts = {}
    for op in ops_named(block.owner, RECORD_TRANSFER):
        if is_load(op):
            tile, lanes = op.operation.opview.sram, (read_subview(op) or {}).get(0)
            one_round = tile.type.rank and tile.type.shape[0] <= VECTORLANE_SIZE
            parts.setdefault(buffer_of(tile), set()).add(lanes if one_round else None)
    handed_on = {buffer_of(v) for loop in ops_named(block.owner, *FOR_LOOPS) for v in get_inits(loop) if is_memref(v)}
    return {b: sorted(of) for b, of in parts.items() if len(of) > 1 and None not in of and b not in handed_on
            and all(a[1] <= c[0] for a, c in zip(sorted(of), sorted(of)[1:]))}


def _rw_buffers_of_compute(cn):
    """({buffer it reads: the lanes it uses what it reads in, None: all}, the buffers it writes)."""
    reads, writes, named, permuted = {}, {}, {}, {}
    def of(v):
        if v not in named:
            named[v] = buffer_of(v, permuted)
        return named[v]
    def rd(v, lanes=None):
        b = of(v)
        if b is not None:
            has = reads.setdefault(b, lanes)
            reads[b] = has and lanes and (min(has[0], lanes[0]), max(has[1], lanes[1]))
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
            lanes = attr_i64_array(op.operation, USED_LANES, None)
            for v in mrefs:
                rd(v, lanes and tuple(lanes))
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
        elif name in _IGNORE_OPS:
            continue
        else:
            raise RuntimeError(
                f"dep_analysis: unclassified memref op '{name}' in a compute node -- "
                f"it touches an SRAM buffer; classify it in _LOAD_OPS/_STORE_OPS")
    return reads, list(writes)


def compute_buffers(cn):
    """(read_buffers, write_buffers) for one compute node: the scratchpad buffers its ops touch."""
    return _rw_buffers_of_compute(cn)
