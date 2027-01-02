"""The sums of 4 rows in every 5 of x, 192 columns over the lanes in the scratchpad (Arg.sizes), read 16 columns at a time
from a lane known at run time. Breaks if the lane of an odd row's element is taken as if its row were whole lane rounds."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, BR, BC = 80, 192, 4, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_parts_of_a_lane_round_and_a_half(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                                  BR: tl.constexpr, BC: tl.constexpr):
        for part in range(0, R // (BR + 1)):
            r = part * (BR + 1) + tl.arange(0, BR)[:, None]
            total = tl.full([BR, BC], 0, tl.float32)
            for c0 in range(0, C, BC):
                c = c0 + tl.arange(0, BC)[None, :]
                total += tl.load(x_ptr + (c + C * r), mask=c < C, other=0.0) * (c + 1)
            tl.store(y_ptr + part * BR + tl.arange(0, BR)[:, None], tl.sum(total, 1)[:, None])

    return tile_scratchpad_argument_parts_of_a_lane_round_and_a_half


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-8, 8, (R * C,), generator=g).float()}


def reference(inputs):
    import torch
    return {"y": (inputs["x"].reshape(R, C) * torch.arange(1, C + 1)).sum(1)[torch.arange(R) % (BR + 1) < BR]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_parts_of_a_lane_round_and_a_half", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "BR": "constexpr",
               "BC": "constexpr"},
    constexprs={"R": R, "C": C, "BR": BR, "BC": BC},
    args=[Arg("x", IN, "float32", (R * C,), SCRATCHPAD, sizes=(4, R // 4, C), strides=(R // 4 * C, C, 1)),
          Arg("y", OUT, "float32", (R // (BR + 1) * BR,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
