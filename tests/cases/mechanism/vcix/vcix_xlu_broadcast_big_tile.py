"""vcix_xlu_broadcast_lane0's push and pop on x[64, 128] f32: 64 rows a lane, 8 a register, so eight
vcix.iv and eight vcix.v.i, the 8-trip loop of each unrolled by the unit scheduler. Breaks if the unit's depth does not accumulate across pushes or the pops come back
out of order. torch: x[:, :1].expand(64, 128)."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N = 64, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def vcix_xlu_broadcast_big_kernel(x_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + offs)
        pytorchsim.vcix("iv", opcode=3, imm=1, args=[x], layout=pytorchsim.lane_layout((1, 0)))
        y = pytorchsim.vcix("v.i", opcode=1, imm=1, args=[], layout=pytorchsim.lane_layout((1, 0)),
                          out=(M, N), dtype=tl.float32)
        tl.store(o_ptr + offs, y)

    return vcix_xlu_broadcast_big_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, N, generator=g, dtype=torch.float32)}


def reference(inputs):
    return {"o": inputs["x"][:, :1].expand(M, N).contiguous()}


SPEC = KernelSpec(
    name="vcix_xlu_broadcast_big_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "M": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("x", IN, "float32", (M, N)), Arg("o", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"passes/1-frontend/01-ttir.mlir": {"pytorchsim_extern.vcix": 2},
               "2-target-independent.mlir": {"pytorchsim.distributed_reduction": 0,
                                       "pytorchsim_extern.vcix": 2},
               "3-target-specific.mlir": {"pytorchsim.distributed_reduction": 0},
               "4-codegen.mlir": {"vcix.iv": 8, "vcix.v.i": 8}},
    # no unit declarations for tpuv3: its loop stays
    expect_ir_on={"tpuv3": {"4-codegen.mlir": {"vcix.iv": 1, "vcix.v.i": 1}}},
)
