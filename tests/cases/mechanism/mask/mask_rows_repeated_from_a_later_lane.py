"""300 rows over the lanes, two lane rounds and 44 lanes of a third: the rows past them, which begin at lane 44 of that
round, hold the pad along an axis the tensors are repeated on, as a scatter's coordinates are beside its dimensions."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, P, D = 300, 16, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def either(p, q):
        return p | q

    @triton.jit
    def rows_repeated_from_a_later_lane_kernel(a_ptr, b_ptr, w_ptr, flag_ptr, out_ptr, R: tl.constexpr,
                                               P: tl.constexpr, D: tl.constexpr):
        y, x, d = tl.arange(0, 512)[:, None, None], tl.arange(0, P)[None, :, None], tl.arange(0, D)[None, None, :]
        a = tl.load(a_ptr + x + P * y, (d < 1) & (y < R), other=0)
        b = tl.load(b_ptr + x + P * y, (d >= 1) & (d < 2) & (y < R), other=0)
        at = tl.where(d < 1, a, tl.where(d < 2, b, tl.where(d < 3, y, 0)))
        w = tl.load(w_ptr + d)
        inside = tl.broadcast_to(y < R, [512, P, D])
        flag = tl.reduce(tl.where(inside, (at < 0) | (at >= w), False), 2, either)
        total = tl.sum(tl.where(inside, at * w, 0), axis=2)
        rows = tl.arange(0, 512)[:, None]
        to = tl.arange(0, P)[None, :] + P * rows
        tl.store(flag_ptr + to, flag.to(tl.int32), rows < R)
        tl.store(out_ptr + to, total, rows < R)

    return rows_repeated_from_a_later_lane_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randint(-2, 9, (R, P), generator=g, dtype=torch.int32),
            "b": torch.randint(-2, 9, (R, P), generator=g, dtype=torch.int32),
            "w": torch.tensor([8, 8, 301, 1], dtype=torch.int32)}


def reference(inputs):
    import torch
    a, b, w = inputs["a"], inputs["b"], inputs["w"]
    at = torch.stack([a, b, torch.arange(R, dtype=torch.int32)[:, None].expand(R, P), torch.zeros_like(a)], dim=2)
    return {"flag": ((at < 0) | (at >= w)).any(2).int(), "out": (at * w).sum(2).int()}


def _rows(name, role):
    return Arg(name, role, "int32", (R * P,), SCRATCHPAD, sizes=(P, R), strides=(1, P), assigned=True,
               readers=({"loops": [[R, P], [P, 1]], "reduced": []},))


SPEC = KernelSpec(
    name="rows_repeated_from_a_later_lane_kernel",
    kernel=kernel,
    signature={**{p: "*i32" for p in ("a_ptr", "b_ptr", "w_ptr", "flag_ptr", "out_ptr")},
               **{c: "constexpr" for c in ("R", "P", "D")}},
    constexprs=dict(R=R, P=P, D=D),
    args=[_rows("a", IN), _rows("b", IN), Arg("w", IN, "int32", (D,), SCRATCHPAD), _rows("flag", OUT),
          _rows("out", OUT)],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
