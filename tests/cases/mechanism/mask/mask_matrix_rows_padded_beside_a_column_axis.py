"""A batched matmul whose left matrices, 4 rows by 4 columns, are in the scratchpad with the columns over the lanes and the
rows together: the rows of the tile past the 4th, which no op reads, lie at the steps of the columns."""
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mask_matrix_window_of_part_runs import B, K, M, SPEC as WINDOWS  # noqa: E402

from pytorchsim_triton_compiler.contract.kernel_spec import IN, SCRATCHPAD, Arg  # noqa: E402

WINDOW_Q = 125
PLACED = {
    "a": Arg("a", IN, "bfloat16", (B, K, M), SCRATCHPAD, sizes=(B, M, K), strides=(K * M, 1, M), assigned=True),
    "s": Arg("s", IN, "bfloat16", (384, M), SCRATCHPAD, sizes=(384, M), strides=(M, 1), assigned=True),
}

SPEC = dataclasses.replace(WINDOWS, args=[PLACED.get(arg.name, arg) for arg in WINDOWS.args],
                           constexprs={**WINDOWS.constexprs, "BLOCK_Q": 128, "WINDOW_Q": WINDOW_Q},
                           grid=((B + WINDOW_Q - 1) // WINDOW_Q, 1, 1))
