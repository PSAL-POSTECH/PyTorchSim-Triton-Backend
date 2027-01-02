"""Rows read in runs of K by `row // K`, beside a reduce over each row: the table's row is loaded in the layout of the rows
that read it and does not cross the lanes.

WHAT IT IS. Qwen3's q_norm + rope + transpose fused into one kernel: rows are (token, head), the norm reduces each row's
128 columns, and rope reads the token's cos row at `row // H`. Loaded into the few lanes its row index fills, the table
was spread over the rest through the XLU: 150k cycles a tile in the layer. As the v6e lays Qwen3's q_norm at 512 tokens,
the 128 columns are on the lanes, which the kernel states: one cross-lane reduction sums the rows, one convert_layout
carries the sums, 1x512, to every lane as one row, and the table's columns are on the lanes as the tile's are, each lane loading its own.

Here R = 512 rows of 128 columns, K = 4: a lane holds one column, and there is no convert_layout: the
fold leaves the sums in every lane, where each reads them.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, D, K = 512, 128, 4


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim as pytorchsim_extra

    @triton.jit
    def ops_row_runs_read_one_table_row_stay_in_a_lane_kernel(x_ptr, c_ptr, o_ptr, R: tl.constexpr,
                                                              D: tl.constexpr, K: tl.constexpr):
        r = tl.arange(0, R)[:, None]
        d = tl.arange(0, D)[None, :]
        x = tl.load(x_ptr + (r * D + d))
        q = pytorchsim_extra.layout_constraint(x * x, pytorchsim_extra.lane_layout((1, 0)))
        s = tl.sum(q, 1)[:, None] / D
        c = tl.load(c_ptr + ((r // K) * D + d))
        tl.store(o_ptr + (r * D + d), x / tl.sqrt(s + 1e-6) * c)

    return ops_row_runs_read_one_table_row_stay_in_a_lane_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R * D, generator=g, dtype=torch.float32),
            "c": torch.randn(R // K * D, generator=g, dtype=torch.float32)}


def reference(inputs):
    import torch
    x = inputs["x"].reshape(R, D)
    c = inputs["c"].reshape(R // K, D).repeat_interleave(K, 0)
    s = (x * x).sum(1, keepdim=True) / D
    return {"o": (x / torch.sqrt(s + 1e-6) * c).reshape(-1)}


SPEC = KernelSpec(
    name="ops_row_runs_read_one_table_row_stay_in_a_lane_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "c_ptr": "*fp32", "o_ptr": "*fp32", "R": "constexpr",
               "D": "constexpr", "K": "constexpr"},
    constexprs={"R": R, "D": D, "K": K},
    args=[Arg("x", IN, "float32", (R * D,)), Arg("c", IN, "float32", (R // K * D,)),
          Arg("o", OUT, "float32", (R * D,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.distributed_reduction": 1, "pytorchsim.convert_layout": 0}},
)
