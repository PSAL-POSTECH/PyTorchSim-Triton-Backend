"""One decode step of vLLM TPU's ragged paged attention v3 (tpu-inference kernels/ragged_paged_attention/v3) over a
bf16 KV cache, the kernel PyTorchSim launches for torchsim::rpa_decode: each sequence's cached K and V read page by
page through its page table, two KV heads at a time and the next pairs ahead, a running softmax over blocks of
tokens, and the new token's K and V written into their page. rpa_decode_e4m3.py is the same step over an E4M3 cache.

The cache holds 512 tokens a sequence, read in blocks of 256; the second sequence ends inside its first block, so its
second is all past the end. The validation suite times this kernel at the lengths measured on a v6e
(validation/attention, kind rpa3_*).

torch equivalent: o = softmax(q @ K[:n].T * scale) @ V[:n] a sequence, after cache[page, n - 1] = (k, v)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, INOUT, OUT  # noqa: E402

B, HKV, G, D, PS, PPS, BKV = 2, 8, 4, 128, 16, 32, 256
LENS = (512, 201)
SCALE = D ** -0.5


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def scores(q, kb, live, SCALE: tl.constexpr):
        s = tl.dot(q, tl.trans(kb.to(tl.bfloat16)), out_dtype=tl.float32) * SCALE
        return tl.where(live[None, :], s, -1.0e30)

    @triton.jit
    def p_v(p, vb, acc, alpha, V_SCALE: tl.constexpr):
        pv = tl.dot(p.to(tl.bfloat16), vb.to(tl.bfloat16), out_dtype=tl.float32) * V_SCALE
        return acc * alpha[:, None] + pv

    @triton.jit
    def head_kv(c_ptr, pg, h, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr, BKV: tl.constexpr):
        base = (pg[:, None, None] * PS + tl.arange(0, PS)[None, :, None]) * (2 * HKV * D)
        return tl.reshape(tl.load(c_ptr + (base + (2 * h) * D + tl.arange(0, 2 * D)[None, None, :])), (BKV, 2, D))

    @triton.jit
    def pair_kv(c_ptr, pages_ptr, b, it: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                PPS: tl.constexpr, BKV: tl.constexpr):
        pg = tl.load(pages_ptr + b * PPS + (it // (HKV // 2)) * BKV // PS + tl.arange(0, BKV // PS))
        h: tl.constexpr = 2 * (it % (HKV // 2))
        return head_kv(c_ptr, pg, h, HKV, D, PS, BKV), head_kv(c_ptr, pg, h + 1, HKV, D, PS, BKV)

    @triton.jit
    def rest(t):
        out = ()
        for i in tl.static_range(1, len(t)):
            out = out + (t[i],)
        return out

    @triton.jit
    def put2(t, at: tl.constexpr, x, y):
        out = ()
        for i in tl.static_range(len(t)):
            if i == at:
                out = out + (x,)
            elif i == at + 1:
                out = out + (y,)
            else:
                out = out + (t[i],)
        return out

    @triton.jit
    def rpa_decode_kernel(q_ptr, k_ptr, v_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr,
                          G: tl.constexpr, D: tl.constexpr, PS: tl.constexpr, PPS: tl.constexpr,
                          BKV: tl.constexpr, SCALE: tl.constexpr, V_SCALE: tl.constexpr, AHEAD: tl.constexpr):
        b = tl.program_id(0)
        rd, rg = tl.arange(0, D), tl.arange(0, G)
        NP: tl.constexpr = HKV // 2
        NI: tl.constexpr = PPS * PS // BKV * NP
        pos = tl.load(lens_ptr + b) - 1  # first: the first block computed needs it
        qs, kns, vns = (), (), ()
        for h in tl.static_range(HKV):
            qs = qs + (tl.load(q_ptr + ((b * HKV + h) * G + rg[:, None]) * D + rd[None, :]),)
            kns = kns + (tl.load(k_ptr + (b * HKV + h) * D + rd),)
            vns = vns + (tl.load(v_ptr + (b * HKV + h) * D + rd),)
        ahead = ()
        for k in tl.static_range(AHEAD + 1):
            ahead = ahead + (pair_kv(c_ptr, pages_ptr, b, k, HKV, D, PS, PPS, BKV),)
        slot = tl.load(pages_ptr + b * PPS + pos // PS) * PS + pos % PS
        ls, ms, accs = (), (), ()
        for h in tl.static_range(HKV):
            ls = ls + (tl.full((G,), 1.0, dtype=tl.float32),)
            ms = ms + (tl.sum(qs[h].to(tl.float32) * kns[h].to(tl.float32)[None, :], axis=1) * SCALE,)
            accs = accs + ((tl.zeros((G, D), dtype=tl.float32) + vns[h].to(tl.float32)[None, :]) * V_SCALE,)
        for i in tl.static_range(NI // NP):
            live = i * BKV + tl.arange(0, BKV) < pos
            for hp in tl.static_range(NP):
                if i * NP + hp + AHEAD + 1 < NI:
                    ahead = ahead + (pair_kv(c_ptr, pages_ptr, b, i * NP + hp + AHEAD + 1, HKV, D, PS, PPS, BKV),)
                kva, kvb = ahead[0]
                ahead = rest(ahead)
                ka, va = tl.split(layout_constraint(tl.permute(kva, (0, 2, 1)), lane_layout((1, 0, 2))))
                kb, vb = tl.split(layout_constraint(tl.permute(kvb, (0, 2, 1)), lane_layout((1, 0, 2))))
                sa = scores(qs[2 * hp], ka, live, SCALE)
                sb = scores(qs[2 * hp + 1], kb, live, SCALE)
                ma, mb = ms[2 * hp], ms[2 * hp + 1]
                na, nb = tl.maximum(ma, tl.max(sa, axis=1)), tl.maximum(mb, tl.max(sb, axis=1))
                aa, ab = tl.exp(ma - na), tl.exp(mb - nb)
                pa, pb = tl.exp(sa - na[:, None]), tl.exp(sb - nb[:, None])
                ls = put2(ls, 2 * hp, ls[2 * hp] * aa + tl.sum(pa, axis=1), ls[2 * hp + 1] * ab + tl.sum(pb, axis=1))
                ms = put2(ms, 2 * hp, na, nb)
                accs = put2(accs, 2 * hp,
                            p_v(pa, tl.where(live[:, None], va, 0.0), accs[2 * hp], aa, V_SCALE),
                            p_v(pb, tl.where(live[:, None], vb, 0.0), accs[2 * hp + 1], ab, V_SCALE))
        for h in tl.static_range(HKV):
            tl.store(o_ptr + ((b * HKV + h) * G + rg[:, None]) * D + rd[None, :],
                     (accs[h] / ls[h][:, None]).to(tl.bfloat16))
        row = c_ptr + slot * (2 * HKV * D) + rd
        for h in tl.static_range(HKV):
            tl.store(row + (2 * h) * D, kns[h])
            tl.store(row + (2 * h + 1) * D, vns[h])

    return rpa_decode_kernel


def spec(kv, token, k_scale, v_scale):
    """The step over a cache of torch dtype `kv` (`token` its pointer in the signature), K and V stored divided by
    their scales."""
    def make_inputs(torch, seed=0):
        g = torch.Generator().manual_seed(seed)

        def cached(*shape):
            return torch.randn(*shape, generator=g).to(getattr(torch, kv))
        return {"q": torch.randn(B, HKV * G, D, generator=g).to(torch.bfloat16), "k": cached(B, HKV, D),
                "v": cached(B, HKV, D), "c": cached(B * PPS, PS, 2 * HKV, D),
                "lens": torch.tensor(LENS, dtype=torch.int32),
                "pages": torch.randperm(B * PPS, generator=g).to(torch.int32)}

    def reference(inputs):
        import torch
        cache = inputs["c"].reshape(B * PPS, PS, 2 * HKV, D).clone()
        k, v, q = (inputs[n].reshape(B, -1, D) for n in ("k", "v", "q"))
        out = []
        for b, n in enumerate(LENS):
            pages = inputs["pages"].reshape(B, PPS)[b].long()
            at = pages[(n - 1) // PS], (n - 1) % PS
            cache[at[0], at[1], 0::2], cache[at[0], at[1], 1::2] = k[b], v[b]
            kv_rows = cache[pages].reshape(PPS * PS, 2 * HKV, D)[:n].float()
            K, V = (kv_rows[:, i::2].repeat_interleave(G, dim=1) for i in (0, 1))
            p = torch.softmax(torch.einsum("hd,thd->ht", q[b].float(), K) * (SCALE * k_scale), dim=-1)
            out.append(torch.einsum("ht,thd->hd", p, V) * v_scale)
        return {"o": torch.stack(out).to(torch.bfloat16), "c": cache}

    return KernelSpec(
        name="rpa_decode_kernel", kernel=kernel,
        signature=dict({n: token for n in ("k_ptr", "v_ptr", "c_ptr")}, q_ptr="*bf16", o_ptr="*bf16",
                       lens_ptr="*i32", pages_ptr="*i32",
                       **{n: "constexpr" for n in ("HKV", "G", "D", "PS", "PPS", "BKV", "SCALE", "V_SCALE", "AHEAD")}),
        constexprs={"HKV": HKV, "G": G, "D": D, "PS": PS, "PPS": PPS, "BKV": BKV, "SCALE": SCALE * k_scale,
                    "V_SCALE": v_scale, "AHEAD": 2},
        args=[Arg("q", IN, "bfloat16", (B, HKV * G, D)), Arg("k", IN, kv, (B, HKV, D)),
              Arg("v", IN, kv, (B, HKV, D)), Arg("c", INOUT, kv, (B * PPS, PS, 2 * HKV, D)),
              Arg("lens", IN, "int32", (B,)), Arg("pages", IN, "int32", (B * PPS,)),
              Arg("o", OUT, "bfloat16", (B, HKV * G, D))],
        grid=(B,), reference=reference, make_inputs=make_inputs,
        rtol=2e-2, atol=2e-2, expect="pass")


SPEC = spec("bfloat16", "*bf16", 1.0, 1.0)
