"""x[4, 32, 64] int32 summed over its first axis, then read whole by every lane: s[None] * w[:, :, None], summed twice.
The read gathers s one of its 64 values a trip, and a gather makes 128 slots where the trip pops 32: the push of every
trip but the first forgets 96. Breaks if the scheduler refuses a loop entered with the units in more than one state."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C, D, Y = 4, 32, 64, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gather_leaves_slots_kernel(x_ptr, w_ptr, o_ptr, R: tl.constexpr, C: tl.constexpr, D: tl.constexpr,
                                   Y: tl.constexpr):
        r, c, d, y = tl.arange(0, R), tl.arange(0, C), tl.arange(0, D), tl.arange(0, Y)
        x = tl.load(x_ptr + r[:, None, None] * C * D + c[None, :, None] * D + d[None, None, :])
        w = tl.load(w_ptr + y[:, None] * C + c[None, :])
        s = tl.sum(x, axis=0)
        tl.store(o_ptr + y, tl.sum(tl.sum(s[None, :, :] * w[:, :, None], axis=2), axis=1))

    return gather_leaves_slots_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-9, 9, (R, C, D), generator=g, dtype=torch.int32),
            "w": torch.randint(-9, 9, (Y, C), generator=g, dtype=torch.int32)}


def reference(inputs):
    s = inputs["x"].sum(0)
    return {"o": (s[None] * inputs["w"][:, :, None]).sum(2).sum(1).to(inputs["x"].dtype)}


SPEC = KernelSpec(
    name="gather_leaves_slots_kernel", kernel=kernel,
    signature={"x_ptr": "*i32", "w_ptr": "*i32", "o_ptr": "*i32", "R": "constexpr", "C": "constexpr",
               "D": "constexpr", "Y": "constexpr"},
    constexprs={"R": R, "C": C, "D": D, "Y": Y},
    args=[Arg("x", IN, "int32", (R, C, D)), Arg("w", IN, "int32", (Y, C)), Arg("o", OUT, "int32", (Y,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
