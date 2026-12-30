"""`(k + K*m) // D % H` with m on Inductor's row program, `group_id * 4 + pid % group_size`: the address is the
affine [m, h, d] walk of a [H, M, D] tensor (a permute fused into an mm's A) where every term is known >= 0, however
long the sum that makes it. Breaks if lowerBoundOf ends after a number of ops: the load is a gather per element."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

H, D = 4, 32
BM, GROUP_M = 8, 4
M, K = 8 * BM, H * D


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_div_rem_row_program_of_groups_kernel(x_ptr, o_ptr, M: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                                                 BM: tl.constexpr, GROUP_M: tl.constexpr):
        K = H * D
        grid_m = M // BM
        pid = tl.program_id(0)
        group_id = pid // GROUP_M
        group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + (pid % group_size)
        m = pid_m * BM + tl.arange(0, BM)
        k = tl.arange(0, D)
        for h in range(0, H):
            xindex = k[None, :] + h * D + K * m[:, None]
            x10 = (xindex // D) % H
            x9 = xindex % D
            v = tl.load(x_ptr + (x9 + D * m[:, None] + (M * D) * x10))
            tl.store(o_ptr + xindex, v)

    return ptr_div_rem_row_program_of_groups_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H * M * D, generator=g, dtype=torch.float32)}


def reference(inputs):
    return {"o": inputs["x"].reshape(H, M, D).permute(1, 0, 2).reshape(-1).clone()}


SPEC = KernelSpec(
    name="ptr_div_rem_row_program_of_groups_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "M": "constexpr", "H": "constexpr", "D": "constexpr",
               "BM": "constexpr", "GROUP_M": "constexpr"},
    constexprs={"M": M, "H": H, "D": D, "BM": BM, "GROUP_M": GROUP_M},
    args=[Arg("x", IN, "float32", (H * M * D,)), Arg("o", OUT, "float32", (M * K,))],
    grid=(M // BM,), reference=reference, make_inputs=make_inputs,
    expect_ir={"1-frontend.mlir": {"tts.gather": 0}},
)
