"""An i1 mask written by one loop and read by another that issues a different width.

    m      = x > 0                               cheap body  -> stays wide
    o      = where(m, a*b + c - a*c, 0)          crowded body -> must narrow

The mask is a real scratchpad buffer between the two, because the compare and the select end up in separate loops.
That is ordinary. What is not is that the two loops need not agree on how many elements one instruction moves, and
the buffer holds them packed, a bit an element, as the vector unit does.

WHY. bufferize gives the buffer a byte an element and tpu-pack-masks makes it an eighth as long, so element k is bit
k % 8 of byte k / 8 whatever the width that moves it. When the elements were addressed a byte each and yet moved
packed (`vsm.v`/`vlm.v` transfer ceil(c/8) bytes), where element k lived depended on the width c. Measured on alibi's
kernel assembly when the two widths first came apart:

    producer, 64 wide    vmsgt.vi v16, v8, -1 ; vsm.v v16, (a2)
                         64 bits -> bytes 0..7 of the row
    consumer, 32 wide    vlm.v v0, (a0) ; addi a0, a0, 32
                         reads bytes 32..35 -- nothing was ever written there

and 6078 of 16384 outputs came back wrong, with no diagnostic anywhere: the IR verifies, the assembly is legal, and
the bytes are simply not the ones the other loop wrote.

WHAT BREAKS THIS. An access whose index is still in elements after its buffer is packed, or a buffer left as bytes:
each read then loads eight times the bits and compares them back into a mask (expect_ir's trunci).

The crowded arm exists to make the consumer narrow; without it both loops pick
the same width by accident and this kernel pins no width.

TORCH: o = where(x > 0, a*b + c - a*c, 0)

A packed i1 mask buffer whose producer and consumer loops pick different vector widths: an element's bit stays where it is whatever the width that moves it.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C, K = 64, 64, 2
N = R * C
KN = K * N


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_i1_buffer_two_widths_kernel(x_ptr, a_ptr, b_ptr, c_ptr, o_ptr,
                                         R: tl.constexpr, C: tl.constexpr):
        i = tl.arange(0, R)
        j = tl.arange(0, C)
        off = i[:, None] * C + j[None, :]
        # Producer: two values live, so this loop keeps the widest count. The
        # static_range below is what keeps the mask a BUFFER rather than letting
        # fuse fold the compare into its one consumer.
        m = tl.load(x_ptr + off) > 0.0
        for k in tl.static_range(2):
            # Consumer: a, b, c and two products live at once, so the register
            # file forces a narrower count here than the compare above chose.
            a = tl.load(a_ptr + k * R * C + off)
            b = tl.load(b_ptr + k * R * C + off)
            c = tl.load(c_ptr + k * R * C + off)
            tl.store(o_ptr + k * R * C + off,
                     tl.where(m, a * b + c - a * c, 0.0))

    return mask_i1_buffer_two_widths_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, generator=g, dtype=torch.float32),
            **{n: torch.randn(KN, generator=g, dtype=torch.float32)
               for n in ("a", "b", "c")}}


def reference(inputs):
    import torch
    x, a, b, c = (inputs[n] for n in ("x", "a", "b", "c"))
    m = (x > 0.0).repeat(K)
    o = torch.where(m, a * b + c - a * c, torch.zeros_like(a))
    return {"o": o.contiguous()}


SPEC = KernelSpec(
    name="mask_i1_buffer_two_widths_kernel",
    kernel=kernel,
    signature={"x_ptr": "*fp32", "a_ptr": "*fp32", "b_ptr": "*fp32",
               "c_ptr": "*fp32", "o_ptr": "*fp32",
               "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (N,)), Arg("a", IN, "float32", (KN,)),
          Arg("b", IN, "float32", (KN,)), Arg("c", IN, "float32", (KN,)),
          Arg("o", OUT, "float32", (KN,))],
    grid=(1,),
    reference=reference,
    make_inputs=make_inputs,
    rtol=1e-4, atol=1e-4,
    expect_ir={"3-target-specific.mlir": {"vector.bitcast": 3, "arith.trunci": 0, "arith.extui": 0}},
)
