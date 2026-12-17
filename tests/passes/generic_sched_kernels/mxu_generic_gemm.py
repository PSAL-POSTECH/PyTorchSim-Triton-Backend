"""C[16, 256] f32 = A[16, 256] bf16 @ B[256, 256] bf16 on the MXU through the generic call only (no tl.dot): the
vmatprep / vmatpush / vmatmul (sf.vc.iv 2 / 1 / 0) and vpop (sf.vc.v.i 2) of Coprocessor examples/tpu/mxu.hpp written
by hand, each tile's pops right behind its vmatmul; operands packed two bf16 rows a word on the host. The MXU's
declaration names these instructions (units/mxu.py): the generic scheduler takes them as the MXU's pushes and pops,
as it takes the dialect's (it refused them as a clash while the declaration named only the dialect's ops)."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, N = 16, 256, 256


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def mxu_generic_gemm(ap_ptr, bp_ptr, c_ptr):
        lane = tl.arange(0, 128)[None, :]
        rows = tl.arange(0, 8)[:, None]
        b_0_0_7_hi = tl.load(bp_ptr + (56 + rows) * 256 + 128 + lane)
        b_0_0_7_lo = tl.load(bp_ptr + (56 + rows) * 256 + 0 + lane)
        b_0_0_6_hi = tl.load(bp_ptr + (48 + rows) * 256 + 128 + lane)
        b_0_0_6_lo = tl.load(bp_ptr + (48 + rows) * 256 + 0 + lane)
        b_0_0_5_hi = tl.load(bp_ptr + (40 + rows) * 256 + 128 + lane)
        b_0_0_5_lo = tl.load(bp_ptr + (40 + rows) * 256 + 0 + lane)
        b_0_0_4_hi = tl.load(bp_ptr + (32 + rows) * 256 + 128 + lane)
        b_0_0_4_lo = tl.load(bp_ptr + (32 + rows) * 256 + 0 + lane)
        b_0_0_3_hi = tl.load(bp_ptr + (24 + rows) * 256 + 128 + lane)
        b_0_0_3_lo = tl.load(bp_ptr + (24 + rows) * 256 + 0 + lane)
        b_0_0_2_hi = tl.load(bp_ptr + (16 + rows) * 256 + 128 + lane)
        b_0_0_2_lo = tl.load(bp_ptr + (16 + rows) * 256 + 0 + lane)
        b_0_0_1_hi = tl.load(bp_ptr + (8 + rows) * 256 + 128 + lane)
        b_0_0_1_lo = tl.load(bp_ptr + (8 + rows) * 256 + 0 + lane)
        b_0_0_0_hi = tl.load(bp_ptr + (0 + rows) * 256 + 128 + lane)
        b_0_0_0_lo = tl.load(bp_ptr + (0 + rows) * 256 + 0 + lane)
        b_0_1_7_hi = tl.load(bp_ptr + (120 + rows) * 256 + 128 + lane)
        b_0_1_7_lo = tl.load(bp_ptr + (120 + rows) * 256 + 0 + lane)
        b_0_1_6_hi = tl.load(bp_ptr + (112 + rows) * 256 + 128 + lane)
        b_0_1_6_lo = tl.load(bp_ptr + (112 + rows) * 256 + 0 + lane)
        b_0_1_5_hi = tl.load(bp_ptr + (104 + rows) * 256 + 128 + lane)
        b_0_1_5_lo = tl.load(bp_ptr + (104 + rows) * 256 + 0 + lane)
        b_0_1_4_hi = tl.load(bp_ptr + (96 + rows) * 256 + 128 + lane)
        b_0_1_4_lo = tl.load(bp_ptr + (96 + rows) * 256 + 0 + lane)
        b_0_1_3_hi = tl.load(bp_ptr + (88 + rows) * 256 + 128 + lane)
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_0_7_hi], layout=pytorchsim.lane_layout(1))
        b_0_1_3_lo = tl.load(bp_ptr + (88 + rows) * 256 + 0 + lane)
        pytorchsim.vcix('iv', opcode=1, imm=11, args=[b_0_0_7_lo], layout=pytorchsim.lane_layout(1))
        b_0_1_2_hi = tl.load(bp_ptr + (80 + rows) * 256 + 128 + lane)
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_0_6_hi], layout=pytorchsim.lane_layout(1))
        b_0_1_2_lo = tl.load(bp_ptr + (80 + rows) * 256 + 0 + lane)
        pytorchsim.vcix('iv', opcode=1, imm=11, args=[b_0_0_6_lo], layout=pytorchsim.lane_layout(1))
        b_0_1_1_hi = tl.load(bp_ptr + (72 + rows) * 256 + 128 + lane)
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_0_5_hi], layout=pytorchsim.lane_layout(1))
        b_0_1_1_lo = tl.load(bp_ptr + (72 + rows) * 256 + 0 + lane)
        pytorchsim.vcix('iv', opcode=1, imm=11, args=[b_0_0_5_lo], layout=pytorchsim.lane_layout(1))
        b_0_1_0_hi = tl.load(bp_ptr + (64 + rows) * 256 + 128 + lane)
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_0_4_hi], layout=pytorchsim.lane_layout(1))
        b_0_1_0_lo = tl.load(bp_ptr + (64 + rows) * 256 + 0 + lane)
        pytorchsim.vcix('iv', opcode=1, imm=11, args=[b_0_0_4_lo], layout=pytorchsim.lane_layout(1))
        a_0_0_hi = tl.load(ap_ptr + (0 + rows) * 256 + 128 + lane)
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_0_3_hi], layout=pytorchsim.lane_layout(1))
        a_0_0_lo = tl.load(ap_ptr + (0 + rows) * 256 + 0 + lane)
        pytorchsim.vcix('iv', opcode=1, imm=11, args=[b_0_0_3_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_0_2_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=11, args=[b_0_0_2_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_0_1_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=11, args=[b_0_0_1_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_0_0_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=11, args=[b_0_0_0_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_1_7_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=-13, args=[b_0_1_7_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_1_6_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=-13, args=[b_0_1_6_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_1_5_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=-13, args=[b_0_1_5_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_1_4_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=-13, args=[b_0_1_4_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_1_3_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=-13, args=[b_0_1_3_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_1_2_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=-13, args=[b_0_1_2_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_1_1_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=-13, args=[b_0_1_1_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=3, args=[b_0_1_0_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=1, imm=-13, args=[b_0_1_0_lo], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=2, imm=7, args=[a_0_0_hi], layout=pytorchsim.lane_layout(1))
        pytorchsim.vcix('iv', opcode=0, imm=7, args=[a_0_0_lo], layout=pytorchsim.lane_layout(1))
        c_0_0_0_0 = pytorchsim.vcix('v.i', opcode=2, imm=0, args=[], layout=pytorchsim.lane_layout(1), out=(8, 128), dtype=tl.float32)
        c_0_0_0_1 = pytorchsim.vcix('v.i', opcode=2, imm=4, args=[], layout=pytorchsim.lane_layout(1), out=(8, 128), dtype=tl.float32)
        c_0_0_1_0 = pytorchsim.vcix('v.i', opcode=2, imm=0, args=[], layout=pytorchsim.lane_layout(1), out=(8, 128), dtype=tl.float32)
        c_0_0_1_1 = pytorchsim.vcix('v.i', opcode=2, imm=4, args=[], layout=pytorchsim.lane_layout(1), out=(8, 128), dtype=tl.float32)
        tl.store(c_ptr + (0 + rows) * 256 + 0 + lane, c_0_0_0_0)
        tl.store(c_ptr + (0 + rows) * 256 + 128 + lane, c_0_0_0_1)
        tl.store(c_ptr + (8 + rows) * 256 + 0 + lane, c_0_0_1_0)
        tl.store(c_ptr + (8 + rows) * 256 + 128 + lane, c_0_0_1_1)

    return mxu_generic_gemm


def _pack(x):
    """bf16 [R, C] -> int32 [R/2, C]: word (j, c) = x[2j, c] | x[2j+1, c] << 16."""
    import torch
    r, c = x.shape
    return x.reshape(r // 2, 2, c).permute(0, 2, 1).contiguous().view(torch.int32).reshape(r // 2, c)


def _unpack(p):
    import torch
    r2, c = p.shape
    return p.contiguous().view(torch.bfloat16).reshape(r2, c, 2).permute(0, 2, 1).reshape(r2 * 2, c)


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(M, K, generator=g, dtype=torch.float32).to(torch.bfloat16)
    b = torch.randn(K, N, generator=g, dtype=torch.float32).to(torch.bfloat16)
    return {"ap": _pack(a), "bp": _pack(b)}


def reference(inputs):
    import torch
    a = _unpack(inputs["ap"]).to(torch.float32)
    b = _unpack(inputs["bp"]).to(torch.float32)
    return {"c": a @ b}


SPEC = KernelSpec(
    name="mxu_generic_gemm", kernel=kernel,
    signature={"ap_ptr": "*i32", "bp_ptr": "*i32", "c_ptr": "*fp32"},
    constexprs={},
    args=[Arg("ap", IN, "int32", (M // 2, K)), Arg("bp", IN, "int32", (K // 2, N)), Arg("c", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=2e-2, atol=2e-2,
)
