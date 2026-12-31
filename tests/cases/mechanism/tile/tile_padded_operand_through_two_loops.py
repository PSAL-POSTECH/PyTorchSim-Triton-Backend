"""x's 384 columns in tiles of 512, each read a group ahead and carried by the loop over the groups, then by the one
over a group's blocks, into a dot. Breaks if the padding is followed through one loop alone: the dot multiplies all
512, for w's end is known at run time only."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

G, B, R, K, N, BK = 6, 2, 128, 384, 128, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_padded_operand_through_two_loops(n_ptr, x_ptr, w_ptr, y_ptr, G: tl.constexpr, B: tl.constexpr,
                                              R: tl.constexpr, K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr):
        r, k, n = tl.arange(0, R), tl.arange(0, BK), tl.arange(0, N)
        w = tl.load(w_ptr + k[:, None] * N + n[None, :], mask=(k[:, None] < K) & (tl.load(n_ptr) > 0), other=0.0)
        x = tl.load(x_ptr + r[:, None] * K + k[None, :], mask=k[None, :] < K, other=0.0)
        for group in range(0, tl.load(n_ptr + G)):
            blocks, tile = tl.load(n_ptr + group), x
            for block in range(0, blocks):
                at = (group * B + block) * R
                tl.store(y_ptr + (at + r)[:, None] * N + n[None, :], tl.dot(tile, w, out_dtype=tl.float32))
                tile = tl.load(x_ptr + (at + R + r)[:, None] * K + k[None, :],
                               mask=((at + R + r < G * B * R) & (block + 1 < blocks))[:, None] & (k < K)[None, :],
                               other=0.0)
            ahead = (group + 1) * B * R + r
            x = tl.load(x_ptr + ahead[:, None] * K + k[None, :],
                        mask=(ahead < G * B * R)[:, None] & (k < K)[None, :], other=0.0)

    return tile_padded_operand_through_two_loops


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"n": torch.tensor([B] * G + [G], dtype=torch.int32),
            **{k: torch.randn(*s, generator=g).to(torch.bfloat16) for k, s in (("x", (G * B * R, K)), ("w", (K, N)))}}


def reference(inputs):
    return {"y": inputs["x"].float() @ inputs["w"].float()}


SPEC = KernelSpec(
    name="tile_padded_operand_through_two_loops", kernel=kernel,
    signature={"n_ptr": "*i32", "x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32", "G": "constexpr",
               "B": "constexpr", "R": "constexpr", "K": "constexpr", "N": "constexpr", "BK": "constexpr"},
    constexprs={"G": G, "B": B, "R": R, "K": K, "N": N, "BK": BK},
    args=[Arg("n", IN, "int32", (G + 1,)), Arg("x", IN, "bfloat16", (G * B * R, K)), Arg("w", IN, "bfloat16", (K, N)),
          Arg("y", OUT, "float32", (G * B * R, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-3,
    expect_ir={"2-target-independent.mlir": {"memref<512x128xbf16": 0}},
)
