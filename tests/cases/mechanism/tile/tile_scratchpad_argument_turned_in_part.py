"""a and b, 10 x 64 each, and y, their elements side by side in rows of 128, are in the scratchpad (Arg.memory), and a
tile has 8 rows, of which its mask leaves 5. Breaks if a turned store bounded along the slot's rows is refused, or writes
more than those rows: rows 0 to 4 are stored last, and past them are rows 5 to 9."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, R, C, B = 2, 5, 64, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_turned_in_part(
            a_ptr, b_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
        r = tl.arange(0, B)[:, None, None]
        c = tl.arange(0, C)[None, :, None]
        x = tl.arange(0, 2)[None, None, :]
        low = tl.where(x < 1, tl.load(a_ptr + (R + r) * C + c, mask=r < R, other=0.0),
                       tl.load(b_ptr + (R + r) * C + c, mask=r < R, other=0.0))
        tl.store(y_ptr + (R + r) * (2 * C) + 2 * c + x, low.to(tl.bfloat16), mask=r < R)
        top = tl.where(x < 1, tl.load(a_ptr + r * C + c, mask=r < R, other=0.0),
                       tl.load(b_ptr + r * C + c, mask=r < R, other=0.0))
        tl.store(y_ptr + r * (2 * C) + 2 * c + x, top.to(tl.bfloat16), mask=r < R)

    return tile_scratchpad_argument_turned_in_part


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(N * R, C, generator=g), "b": torch.randn(N * R, C, generator=g)}


def reference(inputs):
    import torch
    return {"y": torch.stack([inputs[k].reshape(N * R, C) for k in ("a", "b")], 2).reshape(N * R, 2 * C)
            .to(torch.bfloat16)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_turned_in_part", kernel=kernel,
    signature={"a_ptr": "*fp32", "b_ptr": "*fp32", "y_ptr": "*bf16", "R": "constexpr", "C": "constexpr",
               "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("a", IN, "float32", (N * R, C), SCRATCHPAD), Arg("b", IN, "float32", (N * R, C), SCRATCHPAD),
          Arg("y", OUT, "bfloat16", (N * R, 2 * C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0}},
)
