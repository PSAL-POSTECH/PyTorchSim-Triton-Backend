"""Loops whose loads start trips ahead: a loop of 14 trips; a nest of 3 x 4, shorter inside than the trips in flight; a
nest of 3 x 16 whose rows load a tile of their own. Every trip stores what it computes on its tiles, every row its sum.
Breaks it: a trip reads another's buffer, a load past the last trip runs, or a row reads the tile of the row before."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N = 8, 128
TRIPS, ROWS, SHORT, LONG = 14, 3, 4, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_nests_pipelined_kernel(x_ptr, y_ptr, z_ptr, r_ptr, a_ptr, b_ptr, c_ptr, s_ptr, M: tl.constexpr,
                                    N: tl.constexpr, TRIPS: tl.constexpr, ROWS: tl.constexpr, SHORT: tl.constexpr,
                                    LONG: tl.constexpr):
        at = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        for i in range(TRIPS):
            tl.store(a_ptr + i * M * N + at, tl.load(x_ptr + i * M * N + at) * 2.0 + i)
        for r in range(ROWS):
            for k in range(SHORT):
                off = (r * SHORT + k) * M * N
                tl.store(b_ptr + off + at, tl.load(y_ptr + off + at) * 3.0 + r)
        for r in range(ROWS):
            row = tl.load(r_ptr + r * M * N + at)
            total = tl.zeros((M, N), dtype=tl.float32)
            for k in range(LONG):
                off = (r * LONG + k) * M * N
                v = tl.load(z_ptr + off + at) * row
                total += v
                tl.store(c_ptr + off + at, v + k)
            tl.store(s_ptr + r * M * N + at, total)

    return loop_nests_pipelined_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randn((n, M, N), generator=g)
            for name, n in (("x", TRIPS), ("y", ROWS * SHORT), ("z", ROWS * LONG), ("r", ROWS))}


def reference(inputs):
    import torch
    x, y, z = inputs["x"], inputs["y"], inputs["z"].reshape(ROWS, LONG, M, N)
    v = z * inputs["r"][:, None]
    trips, rows, windows = (torch.arange(n, dtype=torch.float32) for n in (TRIPS, ROWS, LONG))
    return {"a": x * 2 + trips[:, None, None], "b": y * 3 + rows.repeat_interleave(SHORT)[:, None, None],
            "c": (v + windows[None, :, None, None]).reshape(ROWS * LONG, M, N), "s": v.sum(1)}


SPEC = KernelSpec(
    name="loop_nests_pipelined_kernel", kernel=kernel,
    signature={**{f"{n}_ptr": "*fp32" for n in "xyzrabcs"},
               **{n: "constexpr" for n in ("M", "N", "TRIPS", "ROWS", "SHORT", "LONG")}},
    constexprs={"M": M, "N": N, "TRIPS": TRIPS, "ROWS": ROWS, "SHORT": SHORT, "LONG": LONG},
    args=[Arg("x", IN, "float32", (TRIPS, M, N)), Arg("y", IN, "float32", (ROWS * SHORT, M, N)),
          Arg("z", IN, "float32", (ROWS * LONG, M, N)), Arg("r", IN, "float32", (ROWS, M, N)),
          Arg("a", OUT, "float32", (TRIPS, M, N)), Arg("b", OUT, "float32", (ROWS * SHORT, M, N)),
          Arg("c", OUT, "float32", (ROWS * LONG, M, N)), Arg("s", OUT, "float32", (ROWS, M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
)
