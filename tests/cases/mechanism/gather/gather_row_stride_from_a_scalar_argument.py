"""A row gather whose row stride is a scalar argument of the kernel, not a constexpr.

    e = tl.load(t_ptr + row[:, None] * st + cols[None, :])

`st` is an i32 the launch passes, so the gather's scale is a run-time value the TOG stage cannot fold. The host
states the gather's positions (kernel_object.GATHER_POSITIONS) and reads that scale from the launch's scalar
value, through the casts the kernel takes it by. It pins that such a kernel compiles and times at all -- it was
refused at the TOG stage ("a gather's scale is a run-time value no scalar runtime attribute states") while
2.0.0-rc1's Gather took the scale as a TOG operand -- and that the value is the launch's: the table's rows are
ST = 80 elements apart, wider than the D = 64 the kernel reads, so a scale of D (or of anything but ST) moves
other bytes and other values.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

VOCAB = 256      # table rows
ST = 80          # elements between two table rows: the scalar argument
D = 64           # elements read per row, in-lane
M = 128          # gathered rows, one per lane


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gather_row_stride_from_a_scalar_argument_kernel(idx_ptr, t_ptr, o_ptr, st,
                                                        D: tl.constexpr, M: tl.constexpr):
        rows = tl.arange(0, M)
        cols = tl.arange(0, D)
        row = tl.load(idx_ptr + rows)
        e = tl.load(t_ptr + row[:, None] * st + cols[None, :])
        tl.store(o_ptr + rows[:, None] * D + cols[None, :], e)

    return gather_row_stride_from_a_scalar_argument_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"idx": torch.randint(0, VOCAB, (M,), generator=g, dtype=torch.int32),
            "t": torch.randn(VOCAB * ST, generator=g, dtype=torch.float32)}


def reference(inputs):
    t = inputs["t"].reshape(VOCAB, ST)[:, :D]
    return {"o": t[inputs["idx"].long()].reshape(-1).contiguous()}


SPEC = KernelSpec(
    name="gather_row_stride_from_a_scalar_argument_kernel",
    kernel=kernel,
    signature={"idx_ptr": "*i32", "t_ptr": "*fp32", "o_ptr": "*fp32", "st": "i32",
               "D": "constexpr", "M": "constexpr"},
    constexprs={"D": D, "M": M},
    args=[Arg("idx", IN, "int32", (M,)),
          Arg("t", IN, "float32", (VOCAB * ST,)),
          Arg("o", OUT, "float32", (M * D,))],
    grid=(1,),
    reference=reference,
    make_inputs=make_inputs,
    rtol=0, atol=0,
    extra={"scalar_args": [("st", "int32_t")], "scalar_values": {"st": ST}},
)
