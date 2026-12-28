"""The softmax the v6e was measured with, in Triton: softmax_pallas_v3.py's one pallas_call (tpu-perf-archive,
harness/softmax), line for line. A program takes one block of `block_rows` rows, so the grid is (R / block_rows,) as the
Pallas grid is, and two programs overlap on the scratchpad as the Pallas pipeline overlaps two steps. Triton's tensors
are powers of two: a C that is not one is padded with -inf, which adds nothing to a row's max or sum, and the padding is
not stored."""
import os

from pytorchsim_triton_compiler.contract.kernel_spec import Arg, KernelSpec

SPEC_FILE = '''"""softmax {R}x{C} at {block_rows} rows a program, written by validation/vector/simulate_shapes.py."""
import importlib.util

_spec = importlib.util.spec_from_file_location("softmax_pallas", {path!r})
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SPEC = _mod.make_spec({R}, {C}, {block_rows})
'''


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def softmax_pallas(x_ptr, o_ptr, C: tl.constexpr, XBLOCK: tl.constexpr, CBLOCK: tl.constexpr):
        rows = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)
        cols = tl.arange(0, CBLOCK)[None, :]
        at = rows[:, None] * C + cols
        x = tl.load(x_ptr + at, mask=cols < C, other=float("-inf")).to(tl.float32)
        e = tl.exp(x - tl.max(x, axis=1)[:, None])
        tl.store(o_ptr + at, (e / tl.sum(e, axis=1)[:, None]).to(tl.bfloat16), mask=cols < C)

    return softmax_pallas


def make_spec(R, C, block_rows):
    """The KernelSpec of the kernel over an R x C input, `block_rows` rows a program."""
    if R % block_rows:
        raise ValueError(f"softmax {R}x{C}: {block_rows} rows a program do not divide the rows")

    def make_inputs(torch, seed=0):
        g = torch.Generator().manual_seed(seed)
        return {"x_ptr": torch.randn(R * C, generator=g).to(torch.bfloat16)}

    def reference(inputs):
        import torch
        x = inputs["x_ptr"].reshape(R, C).to(torch.float32)
        return {"o_ptr": torch.softmax(x, 1).to(torch.bfloat16).reshape(-1)}

    return KernelSpec(
        name="softmax_pallas", kernel=kernel,
        signature={"x_ptr": "*bf16", "o_ptr": "*bf16", "C": "constexpr", "XBLOCK": "constexpr", "CBLOCK": "constexpr"},
        constexprs={"C": C, "XBLOCK": block_rows, "CBLOCK": 1 << (C - 1).bit_length()},
        args=[Arg("x_ptr", "in", "bfloat16", (R * C,)), Arg("o_ptr", "out", "bfloat16", (R * C,))],
        grid=(R // block_rows, 1, 1), parallel_axes=("x",), grid_rule=False, on_chip=(),
        reference=reference, make_inputs=make_inputs)


def write_spec(folder, R, C, block_rows):
    """The spec file of one workload in `folder` (made), which holds nothing else; its path."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "softmax_pallas_spec.py")
    with open(path, "w") as fh:
        fh.write(SPEC_FILE.format(R=R, C=C, block_rows=block_rows, path=os.path.abspath(__file__)))
    return path
