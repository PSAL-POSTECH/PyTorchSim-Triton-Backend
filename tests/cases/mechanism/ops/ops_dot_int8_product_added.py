"""(x * y + a @ b) * s of int8 a and b, int32 x and y and float s, which the source loads behind the dot: the loop at
the pops adds x * y to the sums as integers. Breaks if x * y is the dot's start again, an int32 tile of its own
(expect_ir), or is added as a float (values: the sums need more digits than f32 has)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, M, K = 128, 32, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_int8_product_added(a_ptr, b_ptr, x_ptr, y_ptr, s_ptr, o_ptr, N: tl.constexpr, M: tl.constexpr,
                                   K: tl.constexpr):
        n, m, k = tl.arange(0, N), tl.arange(0, M), tl.arange(0, K)
        a = tl.load(a_ptr + n[:, None] * K + k[None, :])
        b = tl.load(b_ptr + k[:, None] * M + m[None, :])
        x = tl.load(x_ptr + n[:, None] * M + m[None, :])
        y = tl.load(y_ptr + n[:, None] * M + m[None, :])
        total = tl.dot(a, b, acc=x * y)
        s = tl.load(s_ptr + n[:, None] * M + m[None, :])
        tl.store(o_ptr + n[:, None] * M + m[None, :], total.to(tl.float32) * s)

    return ops_dot_int8_product_added


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randint(-128, 128, (N, K), dtype=torch.int8, generator=g),
            "b": torch.randint(-128, 128, (K, M), dtype=torch.int8, generator=g),
            "x": torch.randint(-30000, 30000, (N, M), dtype=torch.int32, generator=g),
            "y": torch.randint(-30000, 30000, (N, M), dtype=torch.int32, generator=g),
            "s": torch.rand(N, M, generator=g)}


def reference(inputs):
    total = inputs["x"] * inputs["y"] + inputs["a"].int() @ inputs["b"].int()
    return {"o": total.float() * inputs["s"]}


SPEC = KernelSpec(
    name="ops_dot_int8_product_added", kernel=kernel,
    signature={"a_ptr": "*i8", "b_ptr": "*i8", "x_ptr": "*i32", "y_ptr": "*i32", "s_ptr": "*fp32",
               "o_ptr": "*fp32", "N": "constexpr", "M": "constexpr", "K": "constexpr"},
    constexprs={"N": N, "M": M, "K": K},
    args=[Arg("a", IN, "int8", (N, K)), Arg("b", IN, "int8", (K, M)),
          Arg("x", IN, "int32", (N, M)), Arg("y", IN, "int32", (N, M)), Arg("s", IN, "float32", (N, M)),
          Arg("o", OUT, "float32", (N, M))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"passes/3-target-specific/04-tpu-lower-dot.mlir": {"affine.vector_store": 0}},
)
