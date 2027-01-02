"""The elements (2, 133) of 4 rows of 200, (7, 3) of 200 rows of 6 and the last of 5 in the scratchpad, each written to a
tensor of its own. Breaks if a tile of one element off lane 0 or in a later row gets another element."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, AT_X, AT_Y = 5, 2 * 200 + 133, 7 * 6 + 3


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_one_of_its_rows_elements(x_ptr, y_ptr, v_ptr, a_ptr, b_ptr, c_ptr,
                                                          AT_X: tl.constexpr, AT_Y: tl.constexpr):
        tl.store(a_ptr + tl.arange(0, 1), tl.broadcast_to(tl.load(x_ptr + AT_X), [1]))
        tl.store(b_ptr + tl.arange(0, 1), tl.broadcast_to(tl.load(y_ptr + AT_Y), [1]))
        tl.store(c_ptr + tl.arange(0, 1), tl.broadcast_to(tl.load(v_ptr + 4), [1]))

    return tile_scratchpad_argument_one_of_its_rows_elements


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(4, 200, generator=g), "y": torch.randn(200, 6, generator=g),
            "v": torch.randn(N, generator=g)}


def reference(inputs):
    return {"a": inputs["x"][2:3, 133], "b": inputs["y"][7:8, 3], "c": inputs["v"][4:]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_one_of_its_rows_elements", kernel=kernel,
    signature={**{p: "*fp32" for p in ("x_ptr", "y_ptr", "v_ptr", "a_ptr", "b_ptr", "c_ptr")},
               "AT_X": "constexpr", "AT_Y": "constexpr"},
    constexprs={"AT_X": AT_X, "AT_Y": AT_Y},
    args=[Arg("x", IN, "float32", (4, 200), SCRATCHPAD), Arg("y", IN, "float32", (200, 6), SCRATCHPAD),
          Arg("v", IN, "float32", (N,), SCRATCHPAD), Arg("a", OUT, "float32", (1,)), Arg("b", OUT, "float32", (1,)),
          Arg("c", OUT, "float32", (1,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
