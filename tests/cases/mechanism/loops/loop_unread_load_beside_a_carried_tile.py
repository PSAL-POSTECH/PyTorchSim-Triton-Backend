"""A trip loads a tile nothing reads, and carries another whose start nothing reads: the load is made beside the carried
tile, not in it. Breaks it: one undefined tile for both, as canonicalize leaves it."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, TRIPS = 64, 3


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_unread_load_beside_a_carried_tile_kernel(x_ptr, y_ptr, o_ptr, N: tl.constexpr, TRIPS: tl.constexpr):
        r = tl.arange(0, N)
        at = r[:, None] * N + r[None, :]
        a = tl.load(x_ptr + at)
        b = tl.load(x_ptr + N * N + r)[None, :] + tl.load(x_ptr + N * N + N + r)[:, None]
        for i in range(TRIPS):
            b = tl.where(r[None, :] < N, a * 0.5, b)
            unread = tl.load(y_ptr + i * N + r)[None, :]
            a = tl.where(r[:, None] < N, tl.load(y_ptr + i * N * N + at), unread)
        tl.store(o_ptr + at, b)

    return loop_unread_load_beside_a_carried_tile_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(2 * N * N, generator=g), "y": torch.randn(TRIPS * N * N, generator=g)}


def reference(inputs):
    return {"o": inputs["y"].reshape(TRIPS, N * N)[TRIPS - 2] * 0.5}


SPEC = KernelSpec(
    name="loop_unread_load_beside_a_carried_tile_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "N": "constexpr", "TRIPS": "constexpr"},
    constexprs={"N": N, "TRIPS": TRIPS},
    args=[Arg("x", IN, "float32", (2 * N * N,)), Arg("y", IN, "float32", (TRIPS * N * N,)),
          Arg("o", OUT, "float32", (N * N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
