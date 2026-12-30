"""x, 3 heads of 128 rows of 128 in the scratchpad (Arg.memory), read a row of all heads at a time and multiplied by w:
the tile has x's rows over its lanes, the slot its columns. Breaks if the rows are taken to lie over the slot's lanes,
or if the fourth head, which the mask leaves out, is read past the slot."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, R, C, N, B = 3, 128, 128, 128, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_heads_side_by_side(
            x_ptr, w_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, K: tl.constexpr, N: tl.constexpr, B: tl.constexpr,
            BK: tl.constexpr):
        r, k, n = tl.program_id(0) * B + tl.arange(0, B), tl.arange(0, BK), tl.arange(0, N)
        x = tl.load(x_ptr + r[:, None] * C + (k // C)[None, :] * (R * C) + (k % C)[None, :],
                    mask=k[None, :] < K, other=0.0)
        w = tl.load(w_ptr + k[:, None] * N + n[None, :], mask=k[:, None] < K, other=0.0)
        tl.store(y_ptr + r[:, None] * N + n[None, :], tl.dot(x, w))

    return tile_scratchpad_argument_heads_side_by_side


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-2, 3, (H, R, C), generator=g).to(torch.bfloat16),
            "w": torch.randint(-2, 3, (H * C, N), generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"].float().transpose(0, 1).reshape(R, H * C) @ inputs["w"].float()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_heads_side_by_side", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32",
               "R": "constexpr", "C": "constexpr", "K": "constexpr", "N": "constexpr", "B": "constexpr",
               "BK": "constexpr"},
    constexprs={"R": R, "C": C, "K": H * C, "N": N, "B": B, "BK": 512},
    args=[Arg("x", IN, "bfloat16", (H, R, C), SCRATCHPAD), Arg("w", IN, "bfloat16", (H * C, N)),
          Arg("y", OUT, "float32", (R, N))],
    grid=(2,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
