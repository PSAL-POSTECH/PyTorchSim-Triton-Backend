"""The sums of 64 rows of x, 47 columns over the lanes in the scratchpad (Arg.sizes), read 16 columns at a time from a lane
known at run time. Breaks if the 47 lanes are cut into parts of 16 with no last one of 15."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, BR, BC = 64, 47, 32, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_parts_of_47_lanes(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                   BR: tl.constexpr, BC: tl.constexpr):
        for r0 in range(0, R, BR):
            r = r0 + tl.arange(0, BR)[:, None]
            total = tl.full([BR, BC], 0, tl.float32)
            for c0 in range(0, C, BC):
                c = c0 + tl.arange(0, BC)[None, :]
                total += tl.load(x_ptr + (c + C * r), mask=c < C, other=0.0) * (c + 1)
            tl.store(y_ptr + r, tl.sum(total, 1)[:, None])

    return tile_scratchpad_argument_parts_of_47_lanes


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-8, 8, (R * C,), generator=g).float()}


def reference(inputs):
    import torch
    return {"y": (inputs["x"].reshape(R, C) * torch.arange(1, C + 1)).sum(1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_parts_of_47_lanes", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "BR": "constexpr",
               "BC": "constexpr"},
    constexprs={"R": R, "C": C, "BR": BR, "BC": BC},
    args=[Arg("x", IN, "float32", (R * C,), SCRATCHPAD, sizes=(4, R // 4, C), strides=(R // 4 * C, C, 1)),
          Arg("y", OUT, "float32", (R,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
