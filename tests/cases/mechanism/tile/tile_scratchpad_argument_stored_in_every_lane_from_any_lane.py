"""Row sums stored in a row of 2048 numbers in the scratchpad (Arg.memory) from number 1776, lane 112, and past its
end, and one number stored at 74 of a row of 128; the launch gives both places. Breaks if a number goes to another lane
or one that is not covered is lost."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

M, N, K, B, FIRST, AT = 2048, 128, 128, 512, 1776, 74


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_stored_in_every_lane_from_any_lane(x_ptr, s_ptr, e_ptr, step, at, M: tl.constexpr,
                                                                    K: tl.constexpr, B: tl.constexpr):
        i, k = tl.arange(0, B), tl.arange(0, K)
        x = tl.load(x_ptr + i[:, None] * K + k[None, :])
        m = step * 8 + i
        tl.store(s_ptr + m, tl.sum(x, 1), mask=m < M)
        one = at + tl.arange(0, 1)
        tl.store(e_ptr + one, tl.load(x_ptr + one))

    return tile_scratchpad_argument_stored_in_every_lane_from_any_lane


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    draw = lambda *n: torch.randint(-64, 64, n, generator=g).float()
    return {"x": draw(B, K), "s": draw(M), "e": draw(N)}


def reference(inputs):
    s, e = inputs["s"].clone(), inputs["e"].clone()
    s[FIRST:] = inputs["x"].sum(1)[:M - FIRST]
    e[AT] = inputs["x"][0, AT]
    return {"s": s, "e": e}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_stored_in_every_lane_from_any_lane", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "e_ptr": "*fp32", "step": "i32", "at": "i32", "M": "constexpr",
               "K": "constexpr", "B": "constexpr"},
    constexprs={"M": M, "K": K, "B": B},
    args=[Arg("x", IN, "float32", (B, K)), Arg("s", INOUT, "float32", (M,), SCRATCHPAD),
          Arg("e", INOUT, "float32", (N,), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    extra={"scalar_args": [("step", "int32_t"), ("at", "int32_t")], "scalar_values": {"step": FIRST // 8, "at": AT}},
)
