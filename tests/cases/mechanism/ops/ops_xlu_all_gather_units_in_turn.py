"""A row of 512 i64 column sums, four in each lane, read whole by every lane: an all-gather of four tiles a word.

WHAT IT PINS. The pops of the two XLUs take turns, a store's registers each: a part of one's result written where the
other's belongs brings the sums of other columns in.

torch equivalent: (x.sum(0) * (arange(C) + 1) + w).sum(1).
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C, Y = 16, 512, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_xlu_all_gather_units_in_turn_kernel(x_ptr, w_ptr, o_ptr, R: tl.constexpr, C: tl.constexpr, Y: tl.constexpr):
        c = tl.arange(0, C)[None, :]
        s = tl.sum(tl.load(x_ptr + tl.arange(0, R)[:, None] * C + c), axis=0)
        t = s[None, :] * (c + 1).to(tl.int64) + tl.load(w_ptr + tl.arange(0, Y)[:, None] * C + c)
        tl.store(o_ptr + tl.arange(0, Y), tl.sum(t, axis=1))

    return ops_xlu_all_gather_units_in_turn_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-2**40, 2**40, (R, C), generator=g),
            "w": torch.randint(-2**40, 2**40, (Y, C), generator=g)}


def reference(inputs):
    import torch
    return {"o": (inputs["x"].sum(0) * (torch.arange(C) + 1) + inputs["w"]).sum(1)}


SPEC = KernelSpec(
    name="ops_xlu_all_gather_units_in_turn_kernel", kernel=kernel,
    signature={"x_ptr": "*i64", "w_ptr": "*i64", "o_ptr": "*i64", "R": "constexpr", "C": "constexpr", "Y": "constexpr"},
    constexprs={"R": R, "C": C, "Y": Y},
    args=[Arg("x", IN, "int64", (R, C)), Arg("w", IN, "int64", (Y, C)), Arg("o", OUT, "int64", (Y,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"3-target-specific.mlir": {'rs2 = 1 : i64': 64}},
    expect_ir_on={"tpuv3": {"3-target-specific.mlir": {'rs2 = 1 : i64': 0}}},
)
