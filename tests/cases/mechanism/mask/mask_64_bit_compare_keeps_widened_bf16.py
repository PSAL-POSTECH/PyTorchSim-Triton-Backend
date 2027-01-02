"""bf16 rows widened to f32, the columns on the lanes, each element kept or negated by a compare of its column's number in
64 bits. Breaks it: the f32 values counted in as many registers as the 64-bit numbers, four where the cast makes two."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

ROWS, COLS, LOW = 64, 128, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_64_bit_compare_keeps_widened_bf16_kernel(x_ptr, o_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                                                      LOW: tl.constexpr):
        at = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
        column = tl.arange(0, COLS)[None, :].to(tl.int64)
        x = tl.load(x_ptr + at).to(tl.float32)
        tl.store(o_ptr + at, tl.where(column < tl.full([1, 1], LOW, tl.int64), x, -x).to(tl.bfloat16))

    return mask_64_bit_compare_keeps_widened_bf16_kernel


def make_inputs(torch, seed=0):
    return {"x": torch.randn((ROWS, COLS), generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)}


def reference(inputs):
    o = inputs["x"].clone()
    o[:, LOW:] = -o[:, LOW:]
    return {"o": o}


SPEC = KernelSpec(
    name="mask_64_bit_compare_keeps_widened_bf16_kernel", kernel=kernel,
    signature={"x_ptr": "*bf16", "o_ptr": "*bf16", "ROWS": "constexpr", "COLS": "constexpr", "LOW": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS, "LOW": LOW},
    args=[Arg("x", IN, "bfloat16", (ROWS, COLS)), Arg("o", OUT, "bfloat16", (ROWS, COLS))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
