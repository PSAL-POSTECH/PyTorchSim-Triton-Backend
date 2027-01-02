"""x and p, 4 and 16 blocks of 1024 rows, scattered along the rows by an index with the row axis first, and u, stored by
rows, with the block axis first. Breaks if an element that keeps its lane crosses an XLU, or a row lands on another."""
from pytorchsim_triton_compiler.contract.kernel_spec import DRAM, IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, F, R, C = 4, 16, 1024, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_reordered_in_its_lanes(at_ptr, x_ptr, y_ptr, u_ptr, v_ptr, p_ptr, q_ptr,
                                                        H: tl.constexpr, F: tl.constexpr, R: tl.constexpr,
                                                        C: tl.constexpr):
        c = tl.arange(0, C)[None, None, :]
        at = tl.load(at_ptr + tl.arange(0, R))
        a, b = tl.arange(0, R)[:, None, None], tl.arange(0, H)[None, :, None]
        x = tl.load(x_ptr + b * R * C + a * C + c)
        tl.store(y_ptr + b * R * C + at[:, None, None] * C + c, x)
        a, b = tl.arange(0, R)[:, None, None], tl.arange(0, F)[None, :, None]
        p = tl.load(p_ptr + b * R * C + a * C + c)
        tl.store(q_ptr + b * R * C + at[:, None, None] * C + c, p)
        a, b = tl.arange(0, H)[:, None, None], tl.arange(0, R)[None, :, None]
        u = tl.load(u_ptr + b * H * C + a * C + c)
        tl.store(v_ptr + a * R * C + at[None, :, None] * C + c, u)

    return tile_scratchpad_argument_reordered_in_its_lanes


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"at": torch.randperm(R, generator=g).to(torch.int32),
            **{k: torch.randn(n * R * C, generator=g).to(torch.bfloat16) for k, n in (("x", H), ("u", H), ("p", F))}}


def reference(inputs):
    import torch
    put = lambda blocks: torch.zeros_like(blocks).index_copy_(1, inputs["at"].long(), blocks).reshape(-1)
    return {"y": put(inputs["x"].view(H, R, C)), "q": put(inputs["p"].view(F, R, C)),
            "v": put(inputs["u"].view(R, H, C).transpose(0, 1).contiguous())}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_reordered_in_its_lanes", kernel=kernel,
    signature={"at_ptr": "*i32", **dict.fromkeys(("x_ptr", "y_ptr", "u_ptr", "v_ptr", "p_ptr", "q_ptr"), "*bf16"),
               **dict.fromkeys(("H", "F", "R", "C"), "constexpr")},
    constexprs={"H": H, "F": F, "R": R, "C": C},
    args=[Arg("at", IN, "int32", (R,))] + [Arg(k, role, "bfloat16", shape, where) for k, role, shape, where in (
        ("x", IN, (H, R, C), SCRATCHPAD), ("y", OUT, (H, R, C), DRAM), ("u", IN, (R, H, C), SCRATCHPAD),
        ("v", OUT, (H, R, C), DRAM), ("p", IN, (F, R, C), SCRATCHPAD), ("q", OUT, (F, R, C), DRAM))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
