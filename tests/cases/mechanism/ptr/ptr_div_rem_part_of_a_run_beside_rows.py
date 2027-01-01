"""`(k + K*m) // D % H` and `% D` where the tile holds half a run of D and its rows step K = H*D: the quotient stands
still along the columns and the remainder only starts elsewhere, so the load is one box. Breaks if visitOperandDiv takes
a tile inside one run of the divisor only where no other axis moves (a gather per element), or if
visitOperandRemAsWrap keeps a wrap no tile crosses (an index per column)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

H, D = 4, 64
BM, BK = 8, D // 2
M, K = 4 * BM, H * D


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_div_rem_part_of_a_run_beside_rows_kernel(x_ptr, o_ptr, M: tl.constexpr, H: tl.constexpr,
                                                     D: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        K = H * D
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        k = tl.arange(0, BK)
        for t in range(0, K // BK):
            xindex = k[None, :] + t * BK + K * m[:, None]
            x10 = (xindex // D) % H
            x9 = xindex % D
            v = tl.load(x_ptr + (x9 + D * m[:, None] + (M * D) * x10))
            tl.store(o_ptr + xindex, v)

    return ptr_div_rem_part_of_a_run_beside_rows_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H * M * D, generator=g, dtype=torch.float32)}


def reference(inputs):
    return {"o": inputs["x"].reshape(H, M, D).permute(1, 0, 2).reshape(-1).clone()}


SPEC = KernelSpec(
    name="ptr_div_rem_part_of_a_run_beside_rows_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "M": "constexpr", "H": "constexpr", "D": "constexpr",
               "BM": "constexpr", "BK": "constexpr"},
    constexprs={"M": M, "H": H, "D": D, "BM": BM, "BK": BK},
    args=[Arg("x", IN, "float32", (H * M * D,)), Arg("o", OUT, "float32", (M * K,))],
    grid=(M // BM,), reference=reference, make_inputs=make_inputs,
    expect_ir={"1-frontend.mlir": {"tts.gather": 0},
               "3-target-specific.mlir": {"togsim.runtime_attribute.index": 0}},
)
