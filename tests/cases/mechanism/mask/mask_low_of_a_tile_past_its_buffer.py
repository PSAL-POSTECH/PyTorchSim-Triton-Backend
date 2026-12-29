"""64 elements, 4096 apart, of a tensor that holds 40, from the 32nd on and where a loaded mask is set. Breaks it: the
tensor's end, counted from the tile's first element, taken for the number of elements behind the mask's low."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

BLOCK, LIVE, LOW, STRIDE = 64, 40, 32, 4096


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_low_of_a_tile_past_its_buffer_kernel(x_ptr, m_ptr, o_ptr, BLOCK: tl.constexpr, LOW: tl.constexpr,
                                                  STRIDE: tl.constexpr):
        i = tl.arange(0, BLOCK)
        keep = tl.load(m_ptr + i) > 0
        tl.store(o_ptr + i, tl.load(x_ptr + i * STRIDE, mask=(i >= LOW) & keep, other=0.0))

    return mask_low_of_a_tile_past_its_buffer_kernel


def make_inputs(torch, seed=0):
    return {"x": torch.randn((LIVE * STRIDE,), generator=torch.Generator().manual_seed(seed)),
            "m": (torch.arange(BLOCK) < LIVE).int()}


def reference(inputs):
    import torch
    o = torch.zeros(BLOCK)
    o[LOW:LIVE] = inputs["x"][::STRIDE][LOW:]
    return {"o": o}


SPEC = KernelSpec(
    name="mask_low_of_a_tile_past_its_buffer_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*i32", "o_ptr": "*fp32", "BLOCK": "constexpr", "LOW": "constexpr",
               "STRIDE": "constexpr"},
    constexprs={"BLOCK": BLOCK, "LOW": LOW, "STRIDE": STRIDE},
    args=[Arg("x", IN, "float32", (LIVE * STRIDE,)), Arg("m", IN, "int32", (BLOCK,)),
          Arg("o", OUT, "float32", (BLOCK,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
