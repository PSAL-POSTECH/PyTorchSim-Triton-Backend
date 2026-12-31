"""x, R rows of H heads of 64 pairs, whose rows lie over the lanes, stored as 128 features a head, whose features do;
both in the scratchpad (Arg.memory). Breaks if the lanes' axis, which the pairs part in other than their order, goes an
element at a time by a permute and not by one exchange, each lane copying its rows before it."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, H = 512, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_lanes_joined_from_pairs(x_ptr, y_ptr, R: tl.constexpr, B: tl.constexpr, C: tl.constexpr):
        for first in range(0, R, B):
            at = (first + tl.arange(0, B)[:, None]) * C + tl.arange(0, C)[None, :]
            tl.store(y_ptr + at, tl.load(x_ptr + at))

    return tile_scratchpad_argument_lanes_joined_from_pairs


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, H * 128, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"].clone()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_lanes_joined_from_pairs", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "R": "constexpr", "B": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "B": 256, "C": H * 128},
    args=[Arg("x", IN, "bfloat16", (R, H * 128), SCRATCHPAD, sizes=(1, R, H, 64, 2),
              strides=(R * H * 128, H * 128, 128, 2, 1)),
          Arg("y", OUT, "bfloat16", (R, H * 128), SCRATCHPAD, sizes=(1, R, H, 128), strides=(R * H * 128, H * 128, 128, 1))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"3-target-specific.mlir": {"vcix.v.i": 128}},
)
