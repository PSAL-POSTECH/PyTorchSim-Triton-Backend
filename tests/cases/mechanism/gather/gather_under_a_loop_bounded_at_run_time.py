"""a paged read whose block count is read at run time: a gather under a loop bounded by min(a length in memory, a constant).

WHAT IT IS. vLLM TPU's ragged paged attention v3 walks a sequence's KV cache a block at a time up to the
sequence's length, which is data (kv_lens), and reads each block's rows through the page table. Reduced from its
mixed (chunked prefill) step to the read alone: every live token's row summed.

WHAT IT USED TO DO.

    Refused: runtime attribute: attribute of the index snapshot of "pytorchsim.transfer"(...) has no static
    capacity on dim 0

The record of the pages a gather reads is an array of one row a trip of every loop around it, sized at compile
time, and a loop's trips were only counted from constant bounds. The length is at most what the page table holds
(PPS pages of PS tokens), and the kernel says so: its bound is min(n, PPS * PS). That constant bounds the trips,
so it sizes the record; the trips a launch runs are the record's extents, as they already were.

WHAT WOULD BREAK THIS
  * counting a loop's trips from constant bounds only -- the refusal above
  * sizing the record by the trips a launch runs -- no fixed array

torch equivalent: o = cache[pages].reshape(-1, D)[:n].sum(0)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

PPS, PS, BK, D = 32, 16, 128, 128     # 512 tokens of page table, a block of 128 tokens (8 pages)
PAGES = 64
N = 300                                # the sequence's length: 3 of the 4 blocks, the third partly


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gather_under_a_loop_bounded_at_run_time(len_ptr, pages_ptr, c_ptr, o_ptr, PPS: tl.constexpr,
                                                PS: tl.constexpr, BK: tl.constexpr, D: tl.constexpr):
        NB: tl.constexpr = PPS * PS // BK
        rd = tl.arange(0, D)
        n = tl.minimum(tl.load(len_ptr), PPS * PS)
        table = tl.reshape(tl.load(pages_ptr + tl.arange(0, PPS)), (NB, BK // PS))
        acc = tl.zeros((D,), dtype=tl.float32)
        kb = 0
        for _ in range(0, n, BK):
            pg = tl.sum(tl.where(tl.arange(0, NB)[:, None] == kb, table, 0), axis=0)
            at = (pg[:, None, None] * PS + tl.arange(0, PS)[None, :, None]) * D + rd[None, None, :]
            rows = tl.reshape(tl.load(c_ptr + at), (BK, D))
            live = kb * BK + tl.arange(0, BK) < n
            acc += tl.sum(tl.where(live[:, None], rows, 0.0), axis=0)
            kb += 1
        tl.store(o_ptr + rd, acc)

    return gather_under_a_loop_bounded_at_run_time


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"len": torch.tensor([N], dtype=torch.int32),
            "pages": torch.randperm(PAGES, generator=g)[:PPS].to(torch.int32),
            "c": torch.randn(PAGES, PS, D, generator=g, dtype=torch.float32)}


def reference(inputs):
    return {"o": inputs["c"][inputs["pages"].long()].reshape(-1, D)[:N].sum(0)}


SPEC = KernelSpec(
    name="gather_under_a_loop_bounded_at_run_time",
    kernel=kernel,
    signature={"len_ptr": "*i32", "pages_ptr": "*i32", "c_ptr": "*fp32", "o_ptr": "*fp32",
               "PPS": "constexpr", "PS": "constexpr", "BK": "constexpr", "D": "constexpr"},
    constexprs={"PPS": PPS, "PS": PS, "BK": BK, "D": D},
    args=[Arg("len", IN, "int32", (1,)),
          Arg("pages", IN, "int32", (PPS,)),
          Arg("c", IN, "float32", (PAGES, PS, D)),
          Arg("o", OUT, "float32", (D,))],
    grid=(1,),
    reference=reference,
    make_inputs=make_inputs,
    rtol=1e-4, atol=1e-3,
)
