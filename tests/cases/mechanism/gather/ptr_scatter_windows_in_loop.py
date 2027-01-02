"""An indexed store of a window per index, tile after tile of one loop, into a tensor no other access reaches: the
scratchpad holds the tensor through the loop, the last of equal indices stays, within a tile and across tiles, and the
windows no index names stay. torch equivalent: o[:, i(k)] = x[k] for k in range(T * N), in order."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, INOUT

T, N, R, C, S = 2, 256, 4, 128, 300


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_scatter_windows_in_loop_kernel(x_ptr, i_ptr, o_ptr, n, N: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
                                           S: tl.constexpr):
        r, c = tl.arange(0, R)[None, None, :], tl.arange(0, C)[:, None, None]
        for first in range(0, n, N):
            k = first + tl.arange(0, N)
            i = (k // 2)[None, :, None].to(tl.int64) + tl.load(i_ptr)
            i = tl.where(i >= 200, i - 150, i)
            x = tl.load(x_ptr + k[None, :, None] * (R * C) + r * C + c)
            tl.store(o_ptr + c + i * C + r * (S * C), x)

    return ptr_scatter_windows_in_loop_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(T * N, R, C, generator=g).to(torch.bfloat16),
            "i": torch.tensor([3], dtype=torch.int64),
            "o": torch.randn(R, S, C, generator=g).to(torch.bfloat16)}


def reference(inputs):
    o = inputs["o"].clone().reshape(R, S, C)
    for k, x in enumerate(inputs["x"].reshape(T * N, R, C)):
        i = k // 2 + int(inputs["i"][0])
        o[:, i - 150 if i >= 200 else i] = x
    return {"o": o}


SPEC = KernelSpec(
    name="ptr_scatter_windows_in_loop_kernel", kernel=kernel,
    signature={"x_ptr": "*bf16", "i_ptr": "*i64", "o_ptr": "*bf16", "n": "i32", "N": "constexpr", "R": "constexpr",
               "C": "constexpr", "S": "constexpr"},
    constexprs={"N": N, "R": R, "C": C, "S": S},
    args=[Arg("x", IN, "bfloat16", (T * N, R, C)), Arg("i", IN, "int64", (1,)), Arg("o", INOUT, "bfloat16", (R, S, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, extra={"scalar_values": {"n": T * N}},
)
