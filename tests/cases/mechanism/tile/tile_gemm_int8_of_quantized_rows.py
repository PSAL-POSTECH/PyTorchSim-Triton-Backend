"""An int8 dot of two K pairs whose inputs the kernel quantizes: its pops add the rows of both matrix arrays. Breaks if
a pop is placed behind the inputs of one array alone."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K = 128, 256, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_int8_of_quantized_rows(x_ptr, s_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        m, n, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
        x = tl.load(x_ptr + m[:, None] * K + k[None, :])
        s = tl.load(s_ptr + m)[:, None]
        a = tl.minimum(tl.maximum(x / s, -128.0), 127.0).to(tl.int8)
        b = tl.load(b_ptr + n[None, :] * K + k[:, None])
        acc = tl.dot(a, b, out_dtype=tl.int32)
        tl.store(c_ptr + m[:, None] * N + n[None, :], acc.to(tl.float32) * s)

    return tile_gemm_int8_of_quantized_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-128, 128, (M, K), generator=g).float() * 2, "s": torch.full((M,), 2.0),
            "b": torch.randint(-128, 128, (N, K), generator=g).to(torch.int8)}


def reference(inputs):
    a, b = (inputs["x"] / 2).long(), inputs["b"].long()
    return {"c": (a @ b.T).float() * 2}


SPEC = KernelSpec(
    name="tile_gemm_int8_of_quantized_rows", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "b_ptr": "*i8", "c_ptr": "*fp32",
               "M": "constexpr", "N": "constexpr", "K": "constexpr"},
    constexprs={"M": M, "N": N, "K": K},
    args=[Arg("x", IN, "float32", (M, K)), Arg("s", IN, "float32", (M,)), Arg("b", IN, "int8", (N, K)),
          Arg("c", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
