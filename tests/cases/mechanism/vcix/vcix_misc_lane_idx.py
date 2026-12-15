"""The misc unit's vlane_idx by its instruction through the generic call (sf.vc.v.i 0; a pure op: units/misc.py), an
8x128 i64 tile, lanes on axis 1: each element its lane's number. torch: arange(N) on every row."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, OUT

M, N = 8, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def vcix_misc_lane_idx_kernel(o_ptr, M: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        y = pytorchsim.vcix("v.i", opcode=0, imm=0, args=[], layout=pytorchsim.lane_layout(1),
                            out=(M, N), dtype=tl.int64)
        tl.store(o_ptr + offs, y)

    return vcix_misc_lane_idx_kernel


def make_inputs(torch, seed=0):
    return {}


def reference(inputs):
    import torch
    return {"o": torch.arange(N, dtype=torch.int64).expand(M, N).contiguous()}


SPEC = KernelSpec(
    name="vcix_misc_lane_idx_kernel", kernel=kernel,
    signature={"o_ptr": "*i64", "M": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("o", OUT, "int64", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
