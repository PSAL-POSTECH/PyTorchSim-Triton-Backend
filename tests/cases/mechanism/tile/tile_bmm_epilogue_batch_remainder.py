"""An f32 bmm of 128 rows, subtracted from s, which PyTorchSim's bmm template indexes by the position in the output, the
batch's rows taken out by a remainder: `(b * M * N + r * N + c) % (M * N) + b * S`; s in the scratchpad (Arg.memory).
Breaks if the remainder stays, or if the f32 rows of A are pushed as one group of 16 registers."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

Q, M, N, K = 2, 128, 128, 128
S = 2 * M * N


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_bmm_epilogue_batch_remainder(a_ptr, b_ptr, s_ptr, y_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                                          S: tl.constexpr):
        q = tl.program_id(1)
        r, c, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
        a = tl.load(a_ptr + q * M * K + r[:, None] * K + k[None, :])
        b = tl.load(b_ptr + q * K * N + k[:, None] * N + c[None, :])
        acc = tl.dot(a, b, tl.zeros((M, N), dtype=tl.float32))
        mask = (r[:, None] < M) & (c[None, :] < N)
        at = c[None, :] + r[:, None] * N + q * (M * N)
        s = tl.load(s_ptr + at % (M * N) + q * S, mask=mask)
        tl.store(y_ptr + at, s - acc, mask=mask)

    return tile_bmm_epilogue_batch_remainder


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randint(-4, 5, (Q, M, K), generator=g).float(),
            "b": torch.randint(-4, 5, (Q, K, N), generator=g).float(),
            "s": torch.randint(-64, 65, (Q, S), generator=g).float()}


def reference(inputs):
    s = inputs["s"].reshape(Q, S)[:, :M * N].reshape(Q, M, N)
    return {"y": s - inputs["a"].reshape(Q, M, K) @ inputs["b"].reshape(Q, K, N)}


SPEC = KernelSpec(
    name="tile_bmm_epilogue_batch_remainder", kernel=kernel,
    signature={"a_ptr": "*fp32", "b_ptr": "*fp32", "s_ptr": "*fp32", "y_ptr": "*fp32", "M": "constexpr",
               "N": "constexpr", "K": "constexpr", "S": "constexpr"},
    constexprs={"M": M, "N": N, "K": K, "S": S},
    args=[Arg("a", IN, "float32", (Q, M, K)), Arg("b", IN, "float32", (Q, K, N)),
          Arg("s", IN, "float32", (Q, S), SCRATCHPAD), Arg("y", OUT, "float32", (Q, M, N), SCRATCHPAD)],
    grid=(1, Q, 1), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"togsim.runtime_attribute.index": 0}},
)
