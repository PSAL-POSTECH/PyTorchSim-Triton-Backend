"""The kernels resident_pair_cases.py compiles: y = x + 1 and z = y * 2 over 512x256 f32 in tiles of 128x256, y
the tensor kept in the scratchpad between them, z from y read transposed, and y updated in place."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, OUT, Arg, KernelSpec

R, C, T = 512, 256, 128
E = R - T // 2
ROWS = ((R, C), (C, 1))
"""y banked on its rows."""
END = ((E, C), (C, 1))
"""A y of E rows banked on its rows."""
COLUMNS = ((C, 1), (R, C))
PAIRS = ((C // 2, 2), (R, C), (2, 1))
"""y with every second column of a row on the next lane: no axis of a kernel's tile steps so."""


def _add_one():
    import triton
    import triton.language as tl

    @triton.jit
    def add_one(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        offs = (tl.program_id(0) * T + tl.arange(0, T))[:, None] * C + tl.arange(0, C)[None, :]
        tl.store(y_ptr + offs, tl.load(x_ptr + offs) + 1.0)
    return add_one


def _times_two():
    import triton
    import triton.language as tl

    @triton.jit
    def times_two(y_ptr, z_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        offs = (tl.program_id(0) * T + tl.arange(0, T))[:, None] * C + tl.arange(0, C)[None, :]
        tl.store(z_ptr + offs, tl.load(y_ptr + offs) * 2.0)
    return times_two


def _transposed_times_two():
    import triton
    import triton.language as tl

    @triton.jit
    def transposed_times_two(y_ptr, z_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        rows = tl.program_id(0) * T + tl.arange(0, T)[None, :]
        cols = tl.arange(0, C)[:, None]
        tl.store(z_ptr + cols * R + rows, tl.load(y_ptr + rows * C + cols) * 2.0)
    return transposed_times_two


def _matmul():
    import triton
    import triton.language as tl

    @triton.jit
    def matmul(x_ptr, w_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        rows, cols = tl.arange(0, R)[:, None] * C, tl.arange(0, C)[None, :]
        w = tl.load(w_ptr + tl.arange(0, C)[:, None] * C + cols)
        tl.store(y_ptr + rows + cols, tl.dot(tl.load(x_ptr + rows + cols), w, allow_tf32=False))
    return matmul


def _padded_sum():
    import triton
    import triton.language as tl

    @triton.jit
    def padded_sum(y_ptr, z_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        r, c = tl.arange(0, 2 * R)[:, None], tl.arange(0, 2 * C)[None, :]
        tile = tl.load(y_ptr + r * C + c, mask=(r < R) & (c < C), other=3.0)
        tl.store(z_ptr + tl.arange(0, 2 * R), tl.sum(tile, axis=1))
    return padded_sum


def _cut_times_two():
    import triton
    import triton.language as tl

    @triton.jit
    def cut_times_two(y_ptr, z_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        r, c = (tl.program_id(0) * T + tl.arange(0, T))[:, None], tl.arange(0, C)[None, :]
        tl.store(z_ptr + r * C + c, tl.load(y_ptr + r * C + c, mask=r < R - T // 2, other=0.0) * 2.0)
    return cut_times_two


def _cut_add_one():
    import triton
    import triton.language as tl

    @triton.jit
    def cut_add_one(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        r, c = (tl.program_id(0) * T + tl.arange(0, T))[:, None], tl.arange(0, C)[None, :]
        tl.store(y_ptr + r * C + c, tl.load(x_ptr + r * C + c) + 1.0, mask=r < R - T // 2)
    return cut_add_one


def _end_add_one():
    import triton
    import triton.language as tl

    @triton.jit
    def end_add_one(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        r, c = (tl.program_id(0) * T + tl.arange(0, T))[:, None], tl.arange(0, C)[None, :]
        inside = r < R - T // 2
        tl.store(y_ptr + r * C + c, tl.load(x_ptr + r * C + c, mask=inside, other=0.0) + 1.0, mask=inside)
    return end_add_one


def _end_times_two():
    import triton
    import triton.language as tl

    @triton.jit
    def end_times_two(y_ptr, z_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        r, c = (tl.program_id(0) * T + tl.arange(0, T))[:, None], tl.arange(0, C)[None, :]
        inside = r < R - T // 2
        tl.store(z_ptr + r * C + c, tl.load(y_ptr + r * C + c, mask=inside, other=0.0) * 2.0, mask=inside)
    return end_times_two


def _padded_add_one():
    import triton
    import triton.language as tl

    @triton.jit
    def padded_add_one(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        r, c = tl.arange(0, 2 * R)[:, None], tl.arange(0, 2 * C)[None, :]
        inside = (r < R) & (c < C)
        tl.store(y_ptr + r * C + c, tl.load(x_ptr + r * C + c, mask=inside, other=0.0) + 1.0, mask=inside)
    return padded_add_one


def _in_place():
    import triton
    import triton.language as tl

    @triton.jit
    def in_place(y_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
        offs = (tl.program_id(0) * T + tl.arange(0, T))[:, None] * C + tl.arange(0, C)[None, :]
        tl.store(y_ptr + offs, tl.load(y_ptr + offs) * 2.0 + 1.0)
    return in_place


_KERNELS = {
    "add_one": (_add_one, (("x", IN, (R, C)), ("y", OUT, (R, C))), lambda i: {"y": i["x"] + 1.0}),
    "times_two": (_times_two, (("y", IN, (R, C)), ("z", OUT, (R, C))), lambda i: {"z": i["y"] * 2.0}),
    "matmul": (_matmul, (("x", IN, (R, C)), ("w", IN, (C, C)), ("y", OUT, (R, C))),
               lambda i: {"y": i["x"] @ i["w"]}),
    "transposed_times_two": (_transposed_times_two, (("y", IN, (R, C)), ("z", OUT, (C, R))),
                             lambda i: {"z": i["y"].T * 2.0}),
    "padded_sum": (_padded_sum, (("y", IN, (R, C)), ("z", OUT, (2 * R,))), None),
    "padded_add_one": (_padded_add_one, (("x", IN, (R, C)), ("y", OUT, (R, C))), lambda i: {"y": i["x"] + 1.0}),
    "cut_times_two": (_cut_times_two, (("y", IN, (R, C)), ("z", OUT, (R, C))), None),
    "cut_add_one": (_cut_add_one, (("x", IN, (R, C)), ("y", OUT, (R, C))), None),
    "end_add_one": (_end_add_one, (("x", IN, (E, C)), ("y", OUT, (E, C))), lambda i: {"y": i["x"] + 1.0}),
    "end_times_two": (_end_times_two, (("y", IN, (E, C)), ("z", OUT, (E, C))), lambda i: {"z": i["y"] * 2.0}),
    "in_place": (_in_place, (("y", INOUT, (R, C)),), lambda i: {"y": i["y"] * 2.0 + 1.0}),
}


def spec(name, **kw):
    """Kernel `name`'s KernelSpec, `kw` its residents or on_chip."""
    kernel, args, reference = _KERNELS[name]

    def make_inputs(torch, seed=0):
        g = torch.Generator().manual_seed(seed)
        return {a: torch.randn(*shape, generator=g) for a, role, shape in args if role != OUT}
    return KernelSpec(
        name=name, kernel=kernel, signature={**{f"{a}_ptr": "*fp32" for a, _, _ in args},
                                             "R": "constexpr", "C": "constexpr", "T": "constexpr"},
        constexprs={"R": R, "C": C, "T": T}, args=[Arg(a, role, "float32", shape) for a, role, shape in args],
        grid=(1 if name in ("matmul", "padded_sum", "padded_add_one") else R // T,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0, **{"graph_prefetch": (), **kw})
