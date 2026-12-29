"""A loop starts from a tile that was updated in another shape and that is still needed: it goes on with a copy of
that. Breaks it: the op that first made the tile, run again in place of the copy."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C, TRIPS = 128, 8, 3


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_starts_from_a_tile_updated_in_another_shape_kernel(x_ptr, a_ptr, b_ptr, t_ptr, u_ptr, R: tl.constexpr,
                                                                C: tl.constexpr, TRIPS: tl.constexpr):
        rows, cols = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        halves = (tl.arange(0, R)[:, None, None] * C + tl.arange(0, 2)[None, :, None] * (C // 2)
                  + tl.arange(0, C // 2)[None, None, :])
        x = tl.load(x_ptr + rows * C + cols)
        tl.store(a_ptr + halves, tl.reshape(x * 2 + 1, (R, 2, C // 2)))
        tl.store(b_ptr + rows * C + cols, x)
        y = tl.load(x_ptr + R * C + halves)
        t = tl.reshape(tl.reshape(rows * C + cols, (R, 2, C // 2)) * 2 + y, (R, C))
        u = t
        for i in range(TRIPS):
            u = u * 2 + 1
        tl.store(t_ptr + rows * C + cols, t)
        tl.store(u_ptr + rows * C + cols, u)

    return loop_starts_from_a_tile_updated_in_another_shape_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-8, 8, (2 * R * C,), generator=g, dtype=torch.int32)}


def reference(inputs):
    import torch
    x, y = inputs["x"].reshape(2, R * C)
    t = torch.arange(R * C, dtype=torch.int32) * 2 + y
    u = t
    for _ in range(TRIPS):
        u = u * 2 + 1
    return {"a": x * 2 + 1, "b": x, "t": t, "u": u}


SPEC = KernelSpec(
    name="loop_starts_from_a_tile_updated_in_another_shape_kernel", kernel=kernel,
    signature={"x_ptr": "*i32", "a_ptr": "*i32", "b_ptr": "*i32", "t_ptr": "*i32", "u_ptr": "*i32",
               "R": "constexpr", "C": "constexpr", "TRIPS": "constexpr"},
    constexprs={"R": R, "C": C, "TRIPS": TRIPS},
    args=[Arg("x", IN, "int32", (2 * R * C,)), Arg("a", OUT, "int32", (R * C,)), Arg("b", OUT, "int32", (R * C,)),
          Arg("t", OUT, "int32", (R * C,)), Arg("u", OUT, "int32", (R * C,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
