"""Rows summed where a bool tensor, one element of it a step of a loop, says so, as Inductor reads a mask along an axis
it loops over. Breaks if the offset a scalar pointer is moved by is lost at the cast a bool load goes through."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

ROWS, COLUMNS = 10, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_bool_element_picked_in_a_loop(m_ptr, x_ptr, y_ptr, ROWS: tl.constexpr, COLUMNS: tl.constexpr):
        c = tl.arange(0, COLUMNS)
        total = tl.full((COLUMNS,), 0.0, tl.float32)
        for r in range(ROWS):
            m = tl.load(m_ptr + r + tl.arange(0, 1))
            total += tl.where(m, tl.load(x_ptr + r * COLUMNS + c), 0.0)
        tl.store(y_ptr + c, total)

    return ptr_bool_element_picked_in_a_loop


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"m": torch.randint(0, 2, (ROWS,), generator=g).bool(),
            "x": torch.randint(-9, 10, (ROWS, COLUMNS), generator=g).float()}


def reference(inputs):
    return {"y": (inputs["x"] * inputs["m"][:, None]).sum(0)}


SPEC = KernelSpec(
    name="ptr_bool_element_picked_in_a_loop", kernel=kernel,
    signature={"m_ptr": "*i1", "x_ptr": "*fp32", "y_ptr": "*fp32", "ROWS": "constexpr", "COLUMNS": "constexpr"},
    constexprs={"ROWS": ROWS, "COLUMNS": COLUMNS},
    args=[Arg("m", IN, "bool", (ROWS,)), Arg("x", IN, "float32", (ROWS, COLUMNS)),
          Arg("y", OUT, "float32", (COLUMNS,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
