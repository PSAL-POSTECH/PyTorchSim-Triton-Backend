"""One prefill step of vLLM TPU's ragged paged attention v3 (tpu-inference kernels/ragged_paged_attention/v3) from an
empty bf16 KV cache: each sequence's query blocks in order, each over the KV blocks up to it, a query and a KV block
read ahead of the one computed, one head's p @ V beside the next head's scores, a running softmax whose state (max, sum,
decay) is LANES equal bf16 copies a row, and the last query block writing the step's K and V into their pages.

Two sequences of 512 tokens at v3's own block sizes (rpa_mixed_blocks): queries of 128 in two parts of 64, KV of 256.
The second sequence ends inside its second KV block, so the rest of that block is masked. rpa_prefill_short_bf16.py is
the step on prompts of 128. The validation suite times this kernel at the lengths measured on a v6e
(validation/attention, kind rpa3_bf16_prefill).

torch equivalent: o = softmax(q @ K.T * scale, causal, keys below the length) @ V a sequence and head, and
cache[pages] = (K, V)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, INOUT, OUT  # noqa: E402

B, HKV, G, D, PS, LANES = 2, 2, 8, 128, 16, 128
SCALE = D ** -0.5


def blocks(g, tokens):
    """v3's (query block, its part, KV block) in tokens for g query heads a KV head."""
    def pages(n):
        return -(-n // PS) * PS
    bq = max(1, min(1024 // g, tokens // 2))
    return bq, min(bq, max(1, min(512 // g, tokens))), pages(min(512, pages(tokens // 2)))


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def queries(q_ptr, first, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                BQC: tl.constexpr, NC: tl.constexpr):
        """The query rows of the block at token `first`, piece by piece and head by head."""
        r, rd = tl.arange(0, BQC * G), tl.arange(0, D)
        qs = ()
        for c in tl.static_range(NC):
            for h in tl.static_range(HKV):
                at = (h * T + first + c * BQC) * G + r
                qs = qs + (tl.load(q_ptr + at[:, None] * D + rd[None, :]),)
        return qs

    @triton.jit
    def empty(HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BQC: tl.constexpr, NC: tl.constexpr,
              LANES: tl.constexpr):
        """A query block's state before its first KV block: (max, sum, accumulator) tuples. A row's max, sum and decay
        are LANES equal bf16 copies, as v3 keeps them."""
        ms, ls, accs = (), (), ()
        for i in tl.static_range(NC * HKV):
            ms = ms + (tl.full((BQC * G, LANES), -1.0e30, dtype=tl.bfloat16),)
            ls = ls + (tl.zeros((BQC * G, LANES), dtype=tl.bfloat16),)
            accs = accs + (tl.zeros((BQC * G, D), dtype=tl.bfloat16),)
        return ms, ls, accs

    @triton.jit
    def kv_block(kv_ptr, base, start, HKV: tl.constexpr, D: tl.constexpr, BKVC: tl.constexpr):
        """The KV block at token `start`: every head's (BKVC, D, 2) of K and V."""
        r2 = tl.arange(0, 2 * D)
        kvs = ()
        for h in tl.static_range(HKV):
            at = (base + start + tl.arange(0, BKVC))[:, None] * (2 * HKV) + 2 * h
            kvs = kvs + (tl.permute(tl.reshape(tl.load(kv_ptr + at * D + r2[None, :]), (BKVC, 2, D)), (0, 2, 1)),)
        return kvs

    @triton.jit
    def write_block(c_ptr, pg, ks, vs, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                    BKVC: tl.constexpr):
        """A KV block stored into its pages `pg`."""
        rd = tl.arange(0, D)
        slot = tl.reshape(pg[:, None] * PS + tl.arange(0, PS)[None, :], (BKVC,)) * (2 * HKV * D)
        for h in tl.static_range(HKV):
            tl.store(c_ptr + (slot[:, None] + (2 * h) * D + rd[None, :]), ks[h])
            tl.store(c_ptr + (slot[:, None] + (2 * h + 1) * D + rd[None, :]), vs[h])

    @triton.jit
    def broadcast_minor(x, K: tl.constexpr):
        """v3's broadcast_minor: a row's equal copies in x as K columns, the first K of them or all of them repeated."""
        R: tl.constexpr = x.shape[0]
        W: tl.constexpr = x.shape[1]
        if K < W:
            x, _ = tl.split(tl.permute(tl.reshape(x, (R, 2, W // 2)), (0, 2, 1)))
            x = broadcast_minor(x, K)
        elif K > W:
            x = tl.reshape(tl.broadcast_to(x[:, None, :], (R, K // W, W)), (R, K))
        return x

    @triton.jit
    def accumulate(x, a, new):
        """v3's update of a sum over the KV blocks, in bf16: decay * x + new."""
        return (broadcast_minor(a, x.shape[1]).to(tl.float32) * x.to(tl.float32) + new).to(tl.bfloat16)

    @triton.jit
    def softmax(s, live, m, l, SCALE: tl.constexpr):
        """v3's step 1 after the scores: (p, max, sum, decay), all in bf16."""
        s = tl.where(live, s * SCALE, -1.0e30)
        m_new = tl.maximum(m, tl.max(s, axis=1, keep_dims=True)).to(tl.bfloat16)
        p = tl.exp(s - broadcast_minor(m_new, s.shape[1]).to(tl.float32))
        a = tl.exp(m.to(tl.float32) - m_new.to(tl.float32)).to(tl.bfloat16)
        l = accumulate(l, a, tl.sum(p, axis=1, keep_dims=True))
        return p.to(tl.bfloat16), m_new, l, a

    @triton.jit
    def put1(t, at: tl.constexpr, x):
        """The tuple `t` with x in place of its entry at `at`."""
        out = ()
        for i in tl.static_range(len(t)):
            if i == at:
                out = out + (x,)
            else:
                out = out + (t[i],)
        return out

    @triton.jit
    def attend(qs, ks, ws, ms, ls, accs, first, start, n, HKV: tl.constexpr, G: tl.constexpr,
               BQC: tl.constexpr, NC: tl.constexpr, BKVC: tl.constexpr, SCALE: tl.constexpr):
        """v3's attention_loop: each head's scores, with the p @ V of the head before it issued beside them."""
        key = start + tl.arange(0, BKVC)
        kts, vs = (), ()
        for h in tl.static_range(HKV):
            kts = kts + (tl.trans(ks[h]),)
            vs = vs + (tl.where(key[:, None] < n, ws[h], 0.0),)
        lives = ()
        for c in tl.static_range(NC):
            row = first + c * BQC + tl.arange(0, BQC * G) // G
            lives = lives + ((row[:, None] >= key[None, :]) & (key[None, :] < n),)
        s = tl.dot(qs[0], kts[0], out_dtype=tl.float32)
        p, m, l, a = softmax(s, lives[0], ms[0], ls[0], SCALE)
        ms, ls = put1(ms, 0, m), put1(ls, 0, l)
        for i in tl.static_range(1, NC * HKV):
            s = tl.dot(qs[i], kts[i % HKV], out_dtype=tl.float32)
            pv = tl.dot(p, vs[(i - 1) % HKV], out_dtype=tl.float32)
            p, m, l, a2 = softmax(s, lives[i // HKV], ms[i], ls[i], SCALE)
            accs = put1(accs, i - 1, accumulate(accs[i - 1], a, pv))
            ms, ls = put1(ms, i, m), put1(ls, i, l)
            a = a2
        I: tl.constexpr = NC * HKV - 1
        pv = tl.dot(p, vs[HKV - 1], out_dtype=tl.float32)
        accs = put1(accs, I, accumulate(accs[I], a, pv))
        return ms, ls, accs

    @triton.jit
    def put_block(o_ptr, first, ls, accs, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                  BQC: tl.constexpr, NC: tl.constexpr):
        """The query block's output, accumulator over sum, stored at token `first`."""
        r, rd = tl.arange(0, BQC * G), tl.arange(0, D)
        for c in tl.static_range(NC):
            for h in tl.static_range(HKV):
                at = (h * T + first + c * BQC) * G + r
                acc, l = accs[c * HKV + h].to(tl.float32), broadcast_minor(ls[c * HKV + h], D).to(tl.float32)
                tl.store(o_ptr + at[:, None] * D + rd[None, :], (acc / l).to(o_ptr.dtype.element_ty))

    @triton.jit
    def rpa_prefill_kernel(q_ptr, kv_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr, T: tl.constexpr,
                           G: tl.constexpr, D: tl.constexpr, L: tl.constexpr, PS: tl.constexpr, PPS: tl.constexpr,
                           BQ: tl.constexpr, BQC: tl.constexpr, BKVC: tl.constexpr, LANES: tl.constexpr,
                           SCALE: tl.constexpr):
        """Sequence pid's prompt of L tokens, its first lens[pid] live: v3's query blocks in order, each over the KV
        blocks up to it and both read one block ahead; the last one writes the prompt's K and V into the cache."""
        b = tl.program_id(0)
        n = tl.load(lens_ptr + b)
        NC: tl.constexpr = BQ // BQC
        LAST: tl.constexpr = L - BQ
        qs = queries(q_ptr, b * L, HKV, T, G, D, BQC, NC)
        kv0, ks, ws = kv_block(kv_ptr, b * L, 0, HKV, D, BKVC), (), ()
        for h in tl.static_range(HKV):
            k0, w0 = tl.split(layout_constraint(kv0[h], lane_layout((1, 0, 2))))
            ks, ws = ks + (k0,), ws + (w0,)
        for first in range(0, LAST, BQ):
            ms, ls, accs = empty(HKV, G, D, BQC, NC, LANES)
            q_next = queries(q_ptr, b * L + first + BQ, HKV, T, G, D, BQC, NC)
            for start in range(0, first + BQ, BKVC):
                after = tl.where(start + BKVC < first + BQ, start + BKVC, 0)
                kvs, k_next, w_next = kv_block(kv_ptr, b * L, after, HKV, D, BKVC), (), ()
                for h in tl.static_range(HKV):
                    kb, wb = tl.split(layout_constraint(kvs[h], lane_layout((1, 0, 2))))
                    k_next, w_next = k_next + (kb,), w_next + (wb,)
                ms, ls, accs = attend(qs, ks, ws, ms, ls, accs, first, start, n, HKV, G, BQC, NC, BKVC, SCALE)
                ks, ws = k_next, w_next
            put_block(o_ptr, b * L + first, ls, accs, HKV, T, G, D, BQC, NC)
            qs = q_next
        ml, ll, accl = empty(HKV, G, D, BQC, NC, LANES)
        for start in range(0, L, BKVC):
            pg = tl.load(pages_ptr + b * PPS + start // PS + tl.arange(0, BKVC // PS))
            after = tl.where(start + BKVC < L, start + BKVC, 0)
            kvs, k_next, w_next = kv_block(kv_ptr, b * L, after, HKV, D, BKVC), (), ()
            for h in tl.static_range(HKV):
                kb, wb = tl.split(layout_constraint(kvs[h], lane_layout((1, 0, 2))))
                k_next, w_next = k_next + (kb,), w_next + (wb,)
            write_block(c_ptr, pg, ks, ws, HKV, D, PS, BKVC)
            ml, ll, accl = attend(qs, ks, ws, ml, ll, accl, LAST, start, n, HKV, G, BQC, NC, BKVC, SCALE)
            ks, ws = k_next, w_next
        put_block(o_ptr, b * L + LAST, ll, accl, HKV, T, G, D, BQC, NC)

    return rpa_prefill_kernel


def spec(L, LENS):
    """The step on two prompts of L tokens, the first LENS of each live."""
    PPS = L // PS
    BQ, BQC, BKVC = blocks(G, L)

    def make_inputs(torch, seed=0):
        g = torch.Generator().manual_seed(seed)

        def bf16(*shape):
            return torch.randn(*shape, generator=g).to(torch.bfloat16)
        return {"q": bf16(HKV, B * L, G, D), "kv": bf16(B * L, 2 * HKV, D), "c": bf16(B * PPS, PS, 2 * HKV, D),
                "lens": torch.tensor(LENS, dtype=torch.int32),
                "pages": torch.randperm(B * PPS, generator=g).to(torch.int32)}

    def reference(inputs):
        import torch
        q, kv = inputs["q"].reshape(HKV, B, L, G, D).float(), inputs["kv"].reshape(B, L, 2 * HKV, D)
        cache = inputs["c"].reshape(B * PPS, PS, 2 * HKV, D).clone()
        cache[inputs["pages"].long()] = kv.reshape(B * PPS, PS, 2 * HKV, D)
        at, out = torch.arange(L), torch.empty(HKV, B, L, G, D)
        for b, n in enumerate(LENS):
            dead = (at[None, :] > at[:, None]) | (at[None, :] >= n)
            for h in range(HKV):
                s = torch.einsum("tgd,kd->gtk", q[h, b], kv[b, :, 2 * h].float()) * SCALE
                p = torch.softmax(s.masked_fill(dead, float("-inf")), dim=-1)
                out[h, b] = torch.einsum("gtk,kd->tgd", p, kv[b, :, 2 * h + 1].float())
        return {"o": out.reshape(HKV, B * L, G, D).to(torch.bfloat16), "c": cache}

    constexprs = {"HKV": HKV, "T": B * L, "G": G, "D": D, "L": L, "PS": PS, "PPS": PPS, "BQ": BQ, "BQC": BQC,
                  "BKVC": BKVC, "LANES": LANES, "SCALE": SCALE}
    return KernelSpec(
        name="rpa_prefill_kernel", kernel=kernel,
        signature=dict({n: "*bf16" for n in ("q_ptr", "kv_ptr", "c_ptr", "o_ptr")}, lens_ptr="*i32", pages_ptr="*i32",
                       **{n: "constexpr" for n in constexprs}),
        constexprs=constexprs,
        args=[Arg("q", IN, "bfloat16", (HKV, B * L, G, D)), Arg("kv", IN, "bfloat16", (B * L, 2 * HKV, D)),
              Arg("c", INOUT, "bfloat16", (B * PPS, PS, 2 * HKV, D)), Arg("lens", IN, "int32", (B,)),
              Arg("pages", IN, "int32", (B * PPS,)), Arg("o", OUT, "bfloat16", (HKV, B * L, G, D))],
        grid=(B,), reference=reference, make_inputs=make_inputs, rtol=3e-2, atol=3e-2, expect="pass")


SPEC = spec(512, (512, 300))
