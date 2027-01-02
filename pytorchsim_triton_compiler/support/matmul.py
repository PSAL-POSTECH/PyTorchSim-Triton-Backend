"""matmul: what a pytorchsim.dot is whatever unit it runs on -- its ops, its m, n and k, the
refusals any lowering of it makes, KEPT_APART, which a lowering stamps on a loop beside a dot it
left a loop, and CARRIED."""
import sys

from ..pipeline import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from .ir_utils import DOT_OPS, FUSED_DOT_OP, name_of, operand_segments  # noqa: E402
from .indexing_maps import MATMUL_K, MATMUL_M, MATMUL_N, matmul_axis  # noqa: E402

MATMUL_OPS = DOT_OPS

class ArrayRefusal(Exception):
    """The array cannot take this matmul."""


def get_k_bound(op):
    """The dot's k_bound (its rows of B at and past it are zeros), or None."""
    bounded = operand_segments(op)[-1] if name_of(op) == FUSED_DOT_OP else len(op.operands) > 3
    return list(op.operands)[-1] if bounded else None


def get_mnk(op):
    mtA, mtB = ir.MemRefType(op.operands[0].type), ir.MemRefType(op.operands[1].type)
    return (mtA.shape[matmul_axis(op, 0, MATMUL_M)],
            mtB.shape[matmul_axis(op, 1, MATMUL_N)],
            mtA.shape[matmul_axis(op, 0, MATMUL_K)])


CARRIED = "pytorchsim.carried"
"""On a dot taken out of its loop over K, and on its reads of C: they take the sum of the iteration before. The v6e, for
which it is a loop still, keeps the sum in its buffer then."""

KEPT_APART = "pytorchsim.kept_apart"
