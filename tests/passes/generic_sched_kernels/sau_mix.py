"""Mixed: the attention unit (SAU), the EUP (exp of a sigmoid gate, tl.exp) and the MXU (an output
projection, tl.dot in bf16) in one kernel: o = sigmoid(g) * attention(q, k, v), y = o @ wo. Written mechanically. Its tensors are declared noalias."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT
import math

T, BR, NB, BC, D = 4, 32, 4, 32, 128
SCALE = math.log2(math.e) / math.sqrt(D)   # the unit computes exp2: Q is scaled by log2(e)/sqrt(d) before its push


def _imm(kind, rows, last=False):
    """sau_push's imm: kind | log2(block registers) << 2 | last << 4, as a signed 5-bit field (8 rows a register)."""
    i = kind | ((rows // 8).bit_length() - 1) << 2 | (16 if last else 0)
    return i - 32 if i >= 16 else i


IQ, IK, IV, IVL = _imm(0, BR), _imm(1, BC), _imm(2, BC), _imm(2, BC, last=True)


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def sau_mix_kernel(q_ptr, k_ptr, v_ptr, g_ptr, wo_ptr, o_ptr, y_ptr, T: tl.constexpr, BR: tl.constexpr, NB: tl.constexpr,
                BC: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                IQ: tl.constexpr, IK: tl.constexpr, IV: tl.constexpr, IVL: tl.constexpr):
        qo = tl.arange(0, BR)[:, None] * D + tl.arange(0, D)[None, :]
        ko = tl.arange(0, BC)[:, None] * D + tl.arange(0, D)[None, :]
        wo_offs = tl.arange(0, D)[:, None] * D + tl.arange(0, D)[None, :]
        wo = tl.load(wo_ptr + wo_offs)
        for t in tl.static_range(T):
            q = tl.load(q_ptr + t * BR * D + qo) * SCALE
            pytorchsim.vcix("iv", opcode=3, imm=IQ, args=[q], layout=pytorchsim.lane_layout(1))
            for b in tl.static_range(NB - 1):
                k = tl.load(k_ptr + b * BC * D + ko)
                pytorchsim.vcix("iv", opcode=3, imm=IK, args=[k], layout=pytorchsim.lane_layout(1))
                v = tl.load(v_ptr + b * BC * D + ko)
                pytorchsim.vcix("iv", opcode=3, imm=IV, args=[v], layout=pytorchsim.lane_layout(1))
            k = tl.load(k_ptr + (NB - 1) * BC * D + ko)
            pytorchsim.vcix("iv", opcode=3, imm=IK, args=[k], layout=pytorchsim.lane_layout(1))
            v = tl.load(v_ptr + (NB - 1) * BC * D + ko)
            pytorchsim.vcix("iv", opcode=3, imm=IVL, args=[v], layout=pytorchsim.lane_layout(1))   # last V: closes the tile
            o = pytorchsim.vcix("v.i", opcode=1, imm=0, args=[], layout=pytorchsim.lane_layout(1), out=(BR, D),
                                dtype=tl.float32)
            g = tl.load(g_ptr + t * BR * D + qo)
            o = o / (1.0 + tl.exp(-g))
            tl.store(o_ptr + t * BR * D + qo, o)
            y = tl.dot(o.to(tl.bfloat16), wo)
            tl.store(y_ptr + t * BR * D + qo, y)

    return sau_mix_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"q": torch.randn(T * BR, D, generator=g, dtype=torch.float32),
            "k": torch.randn(NB * BC, D, generator=g, dtype=torch.float32),
            "v": torch.randn(NB * BC, D, generator=g, dtype=torch.float32),
            "g": torch.randn(T * BR, D, generator=g, dtype=torch.float32),
            "wo": (torch.randn(D, D, generator=g) / math.sqrt(D)).to(torch.bfloat16)}


def reference(inputs):
    import torch
    q, k, v = inputs["q"], inputs["k"], inputs["v"]
    o = torch.softmax((q @ k.T) / math.sqrt(D), dim=1) @ v
    o = o * torch.sigmoid(inputs["g"])
    return {"o": o.contiguous(), "y": (o.to(torch.bfloat16).float() @ inputs["wo"].float()).contiguous()}


SPEC = KernelSpec(
    name="sau_mix_kernel", kernel=kernel,
    signature={"q_ptr": "*fp32", "k_ptr": "*fp32", "v_ptr": "*fp32", "o_ptr": "*fp32", "g_ptr": "*fp32", "wo_ptr": "*bf16", "y_ptr": "*fp32",
               "T": "constexpr", "BR": "constexpr", "NB": "constexpr", "BC": "constexpr", "D": "constexpr",
               "SCALE": "constexpr", "IQ": "constexpr", "IK": "constexpr", "IV": "constexpr", "IVL": "constexpr"},
    constexprs={"T": T, "BR": BR, "NB": NB, "BC": BC, "D": D, "SCALE": SCALE, "IQ": IQ, "IK": IK, "IV": IV,
                "IVL": IVL},
    args=[Arg("q", IN, "float32", (T * BR, D)), Arg("k", IN, "float32", (NB * BC, D)),
          Arg("v", IN, "float32", (NB * BC, D)), Arg("g", IN, "float32", (T * BR, D)), Arg("wo", IN, "bfloat16", (D, D)), Arg("o", OUT, "float32", (T * BR, D)), Arg("y", OUT, "float32", (T * BR, D))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    noalias=tuple(range(7)),   # every tensor is its own memory (the harness gives each its own)
    rtol=1e-3, atol=1e-3,
)
