"""Two tensors of 12288 rows of 128 in the scratchpad (Arg.memory), each with another one after it, read by tiles of
8192 rows from a row the launch gives, 8192: u keeps the pad past the last row, v leaves those rows out. Breaks if a
value of the tensor after it reaches a result."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, B, FIRST = 12288, 128, 8192, 8192


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_at_a_run_time_row(z_ptr, x_ptr, y_ptr, u_ptr, v_ptr, first, M: tl.constexpr,
                                                   K: tl.constexpr, B: tl.constexpr):
        i, k = tl.arange(0, B)[:, None], tl.arange(0, K)[None, :]
        m = first + i
        x = tl.load(x_ptr + m * K + k, mask=m < M, other=1.0)
        tl.store(u_ptr + i * K + k, -x)
        y = tl.load(y_ptr + m * K + k, mask=m < M)
        tl.store(v_ptr + m * K + k, -y, mask=m < M)
        z = tl.load(z_ptr + i * K + k)
        tl.store(z_ptr + i * K + k, z + z)

    return tile_scratchpad_argument_at_a_run_time_row


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    draw = lambda n: torch.randn(n, K, generator=g).to(torch.bfloat16)
    return {"z": draw(B) + 64, "x": draw(M), "y": draw(M) + 32, "v": torch.zeros(M, K, dtype=torch.bfloat16)}


def reference(inputs):
    import torch
    past = torch.ones(FIRST + B - M, K, dtype=torch.bfloat16)
    v = inputs["v"].clone()
    v[FIRST:] = -inputs["y"][FIRST:]
    return {"u": -torch.cat((inputs["x"][FIRST:], past)), "v": v, "z": inputs["z"] + inputs["z"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_at_a_run_time_row", kernel=kernel,
    signature={"z_ptr": "*bf16", "x_ptr": "*bf16", "y_ptr": "*bf16", "u_ptr": "*bf16", "v_ptr": "*bf16",
               "first": "i32", "M": "constexpr", "K": "constexpr", "B": "constexpr"},
    constexprs={"M": M, "K": K, "B": B},
    args=[Arg("z", INOUT, "bfloat16", (B, K), SCRATCHPAD), Arg("x", IN, "bfloat16", (M, K), SCRATCHPAD),
          Arg("y", IN, "bfloat16", (M, K), SCRATCHPAD), Arg("u", OUT, "bfloat16", (B, K), SCRATCHPAD),
          Arg("v", INOUT, "bfloat16", (M, K), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    extra={"scalar_args": [("first", "int32_t")], "scalar_values": {"first": FIRST}},
)
