"""A kernel writes the Misc unit's unpack_lo by its encoding (v.iv 2, imm 8); the compiler enforces the
layout it names, lanes on axis 1 of an 8x128 tile, and passes the encoding through, from a function the kernel
calls too. Pins the
#ttg.blocked layout in 01-ttir, its two pins in 04-anchored and one vcix.v.iv in 4-codegen, no
crossing. Row i of the result is the low (even i) or high (odd i) bf16 of row i // 2, as an f32's bits."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N = 8, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def unpack(x):
        return pytorchsim.vcix("v.iv", opcode=2, imm=8, args=[x], layout=pytorchsim.lane_layout((1, 0)))

    @triton.jit
    def vcix_lane_layout_kernel(x_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + offs)
        tl.store(o_ptr + offs, unpack(x))

    return vcix_lane_layout_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(0, 1 << 30, (M, N), generator=g, dtype=torch.int32)}


def reference(inputs):
    import torch
    x = inputs["x"]
    rows = [((x[i // 2] >> (16 * (i & 1))) & 0xFFFF) << 16 for i in range(M)]
    return {"o": torch.stack(rows)}


SPEC = KernelSpec(
    name="vcix_lane_layout_kernel", kernel=kernel,
    signature={"x_ptr": "*i32", "o_ptr": "*i32", "M": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("x", IN, "int32", (M, N)), Arg("o", OUT, "int32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=0, atol=0,
    expect_ir={"passes/1-frontend/01-ttir.mlir": {"pytorchsim_extern.vcix": 1, "threadsPerWarp = [1, 128]": 1},
               "passes/1-frontend/04-anchored.mlir": {"pytorchsim_extern.vcix": 1, "pytorchsim_extern.layout_constraint": 2},
               "2-target-independent.mlir": {"pytorchsim.distributed_reduction": 0},
               "4-codegen.mlir": {"vcix.v.iv": 1}},
)
