"""Results of dots, the columns on the lanes, stored with their 64 rows there: 64 of the 128 slots of each transpose
stay unread.

WHAT IT PINS. A push forgets the slots the last pop left. Another transpose leaves as many, so the scheduler keeps
whose slots a push forgets, not only how many.

torch equivalent: t = p @ v; s = t + x; 2 * s + t; p @ v + (c.amax(1) - t) / 2; t.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

ROWS, COLS, TWICE = 64, 128, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_xlu_half_the_lanes_left_by_each_transpose_kernel(x_ptr, c_ptr, p_ptr, v_ptr, q_ptr, r_ptr, o_ptr,
                                                             ROWS: tl.constexpr, COLS: tl.constexpr,
                                                             TWICE: tl.constexpr):
        m, l, b = tl.arange(0, ROWS), tl.arange(0, COLS), tl.arange(0, TWICE)
        at = m[:, None] * COLS + l[None, :]
        at3 = (m[:, None, None] * TWICE + b[None, :, None]) * COLS + l[None, None, :]
        x, c = tl.load(x_ptr + at), tl.load(c_ptr + m[:, None] * TWICE + b[None, :])
        p, v = tl.load(p_ptr + m[:, None] * ROWS + m[None, :]), tl.load(v_ptr + at)
        s, t = tl.dot(p, v, acc=x), tl.dot(p, v)
        both = s + t
        tl.store(q_ptr + at3, tl.broadcast_to(s[:, None, :] + both[:, None, :], (ROWS, TWICE, COLS)))
        most = tl.max(c, axis=1)[:, None].to(tl.float32)
        tl.store(r_ptr + at, tl.dot(p, v, acc=(most - t) * 0.5))
        tl.store(o_ptr + at3, tl.broadcast_to(t[:, None, :], (ROWS, TWICE, COLS)))

    return ops_xlu_half_the_lanes_left_by_each_transpose_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    draw = lambda *shape: torch.randint(-4, 5, shape, generator=g)
    return {"x": draw(ROWS, COLS).to(torch.float32), "c": draw(ROWS, TWICE).to(torch.bfloat16),
            "p": draw(ROWS, ROWS).to(torch.bfloat16), "v": draw(ROWS, COLS).to(torch.bfloat16)}


def reference(inputs):
    t = inputs["p"].float() @ inputs["v"].float()
    s, most = t + inputs["x"], inputs["c"].float().amax(1, keepdim=True)
    twice = lambda y: y[:, None, :].expand(ROWS, TWICE, COLS).contiguous()
    return {"q": twice(2 * s + t), "r": t + (most - t) * 0.5, "o": twice(t)}


SPEC = KernelSpec(
    name="ops_xlu_half_the_lanes_left_by_each_transpose_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "c_ptr": "*bf16", "p_ptr": "*bf16", "v_ptr": "*bf16", "q_ptr": "*fp32",
               "r_ptr": "*fp32", "o_ptr": "*fp32", "ROWS": "constexpr", "COLS": "constexpr", "TWICE": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS, "TWICE": TWICE},
    args=[Arg("x", IN, "float32", (ROWS, COLS)), Arg("c", IN, "bfloat16", (ROWS, TWICE)),
          Arg("p", IN, "bfloat16", (ROWS, ROWS)), Arg("v", IN, "bfloat16", (ROWS, COLS)),
          Arg("q", OUT, "float32", (ROWS, TWICE, COLS)), Arg("r", OUT, "float32", (ROWS, COLS)),
          Arg("o", OUT, "float32", (ROWS, TWICE, COLS))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
