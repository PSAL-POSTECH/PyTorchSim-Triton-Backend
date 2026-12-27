"""An f32 exp on the EUP: a push of its argument (sf.vc.vv opcode 3) and a pop of its answer (sf.vc.v.x
opcode 3), the pushes ahead of the pops. tpuv6e's EUP holds 26 registers (tpu_sfu_queue_registers
16 + tpu_sfu_latency_cycles 10), three groups of LMUL 8, so the loop keeps the kernel's LMUL. Without the
SFU's exp (math_late_cases pops it) the exp stays math.exp after transform and is refused by name. Here y
is written over x's buffer: every trip reads and writes only its own elements, so the loop is still
pipelined (eup_pipeline_cases pins the loops that are not)."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N = 32768
# No math.exp left, eight pushes and eight pops: the loop's four trips unrolled, the eight registers of each four a push, as
# many as the vector ALU takes in a cycle (gem5.vpu_valu_slots).
EUP_COUNTS = {'"llvm.riscv.sf.vc.vv.se"': 8, '"llvm.riscv.sf.vc.v.x.se"': 8, "pytorchsim.math.exp": 0,
              "pytorchsim.eup_pipeline": 0}


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_exp_on_the_eup_kernel(x_ptr, y_ptr, N: tl.constexpr):
        r = tl.arange(0, N)
        tl.store(y_ptr + r, tl.exp(tl.load(x_ptr + r)))

    return ops_exp_on_the_eup_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, generator=g, dtype=torch.float32)}


def reference(inputs):
    return {"y": inputs["x"].exp()}


SPEC = KernelSpec(
    name="ops_exp_on_the_eup_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("x", IN, "float32", (N,)), Arg("y", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.math.exp": 1}, "3-target-specific.mlir": {k: v for k, v in EUP_COUNTS.items() if "riscv" not in k and "vcix" not in k},
               "4-codegen.mlir": {k: v for k, v in EUP_COUNTS.items() if "riscv" in k or "vcix" in k}},
    # no unit declarations for tpuv3: its loop stays, the eight registers of a trip two a push, as many as its vector ALU takes in a cycle
    expect_ir_on={"tpuv3": {"4-codegen.mlir": {'"llvm.riscv.sf.vc.vv.se"': 4, '"llvm.riscv.sf.vc.v.x.se"': 4}}},
)
