"""An f32 sum one of whose terms is the product of two bf16 values, as one instruction: Zvfbfwma's vfwmaccbf16.

Only a sum that goes on in bf16 alone: each of its readers rounds it to bf16 or is such a sum itself. One TPU v6e then
multiplies and adds a register of bf16 in two slots of its vector ALU, as the instruction does. Where the sum stays
f32 it takes eight, those of the two widenings, the product and the sum, and they are left
(tpu-perf-archive runs/v6e/hw/vector_slots/2026-12-28_pallas).

A product from 2^-134 up to 2^128 gives the same sum as before: its 16 significant bits are exact in f32, so the sum
alone is rounded. One outside that range is rounded, or infinite, as an op of its own, and is not here."""
import mlir.ir as ir

from .....support.ir_utils import producer, walk
from ..pytorchsim_tpu import Bf16MaccOp
from .split_groups import get_vector

EXTENSION = "zvfbfwma"
MACC = Bf16MaccOp.OPERATION_NAME


def run(module, subtarget):
    """Each such sum of `module` made the instruction, on a machine whose isa names it. How many were."""
    if EXTENSION not in subtarget.isa:
        return 0
    widest = subtarget.vlen_bits * subtarget.max_lmul // 32
    count = 0
    for op in reversed([o for o in walk(module.operation) if o.name == "arith.addf"]):      # each after its readers
        n, element = get_vector(op.results[0]) or (0, None)
        if isinstance(element, ir.F32Type) and n <= widest and _is_read_in_bf16(op.results[0]):
            count += _fuse(op)
    return count


def _is_read_in_bf16(v):
    """Whether every reader of the f32 `v` rounds it to bf16 or is the instruction."""
    readers = [u.owner.operation for u in v.uses]
    return all(o.name == MACC or o.name == "arith.truncf" and _is_bf16(o.results[0]) for o in readers)


def _fuse(op):
    """The sum `op` made the instruction if a term of it is a product, read here alone, of two widened bf16 values.
    Whether it was."""
    x, y = op.operands
    for start, term in ((x, y), (y, x)):
        product = producer(term)
        if product is None or product.name != "arith.mulf" or len(list(term.uses)) > 1:
            continue
        widened = [producer(v) for v in product.operands]
        if all(o is not None and o.name == "arith.extf" and _is_bf16(o.operands[0]) for o in widened):
            unread = [op, product, *set(widened)]
            with ir.InsertionPoint(op), op.location:
                made = Bf16MaccOp(start.type, start, *(o.operands[0] for o in widened)).result
            op.results[0].replace_all_uses_with(made)
            for o in unread:
                if not list(o.results[0].uses):
                    o.erase()
            return True
    return False


def _is_bf16(v):
    return isinstance(get_vector(v)[1], ir.BF16Type)
