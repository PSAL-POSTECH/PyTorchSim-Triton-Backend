"""pytorchsim-fold-round-trip: a value rounded to a narrower float and widened straight back is read
as it was before the rounding.

W(N(y)) -- arith.extf of arith.truncf of y, back to y's own type -- is y rounded to the narrow type
and held in the wide one. A kernel that chains two graph nodes (a matmul whose result tensor is bf16,
then an elementwise op that computes in f32) carries it at the seam: the rounding is the first node's
result type, not a step of the computation. Every reader of W reads y; W goes, and N with it when
nothing else reads it (a stored narrow tile keeps its N).

This drops a rounding, so the result is the one computed without it: the same bits where the reader
commutes with rounding and rounds again itself (max with a constant the narrow type holds, a select
of such), and within one rounding step of the narrow type elsewhere. Run after commute_rounding, which
moves a rounding it can prove exact instead of dropping it."""

from ..utils.ir_utils import funcs, op_of, producer, walk
from .. import pass_name

NAME = pass_name(__name__)


def run(module, **_opts):
    for f in funcs(module):
        for w in [x for x in walk(f.operation) if x.name == "arith.extf"]:
            n = producer(w.operands[0])
            if n is None or n.name != "arith.truncf" or n.operands[0].type != w.results[0].type:
                continue
            w.results[0].replace_all_uses_with(n.operands[0])
            w.erase()
            if not list(n.results[0].uses):
                n.erase()
    return module
