"""declcheck spec: the systolic attention unit (sau::Sau, tools/sched_oracle/sau_model/sau.hpp) as generic_sched/units/sau.py names
its ops (generic vcix calls sf.vc.iv 3 / sf.vc.v.i 1, by their instruction: "vcix.<form>" with opcode and imm, as
declsim finds them). Test code: names its unit on purpose.
A tile: Q, then n (K, V) pairs (with sau_score_entries > 1 sometimes K K V V), each a block of 2^k registers pushed as
instructions of 1, 2, 4 or 8 registers; the last V block with imm bit 4. Pops of 1..8 registers take a tile's Q registers."""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_keys import BASE_V6E  # noqa: E402
from speckit import LMUL, interleave, with_bits, word  # noqa: E402

SPUSH, SPOP = 0x2E00305B, 0x0400305B
TIMINGS = {
    "fsa": dict(sau_load_cycles_per_row=1, sau_qk_cycles_per_row=3, sau_exp_cycles=10, sau_pv_cycles_per_row=2,
                sau_final_cycles_per_row=2, sau_final_cycles=20),
    "fast": dict(sau_load_cycles_per_row=1, sau_qk_cycles_per_row=1, sau_exp_cycles=1, sau_pv_cycles_per_row=1,
                 sau_final_cycles_per_row=1, sau_final_cycles=1),
    "slow": dict(sau_load_cycles_per_row=2, sau_qk_cycles_per_row=6, sau_exp_cycles=20, sau_pv_cycles_per_row=4,
                 sau_final_cycles_per_row=4, sau_final_cycles=40),
}


def imm_of(kind, size, last=False):
    return kind | (size.bit_length() - 1) << 2 | (16 if last else 0)


def push(kind, regs, size, last=False, bits=32, imm=None):
    """One instruction of `regs` registers of a block of `size` registers (8 rows a register)."""
    i = (imm_of(kind, size, last) if imm is None else imm) & 31     # the 5-bit field; the attribute is it signed
    return {"name": "vcix.iv", "attrs": {"opcode": 3, "imm": i - 32 if i & 16 else i}, "regs": regs, "bits": bits, "vl": 8 * regs,
            "insn": (word(SPUSH, rs1=i, rd=0, rs2=8), 8 * regs, bits, LMUL[regs])}


def block(rng, kind, size, last=False):
    out, left = [], size
    while left:
        r = rng.choice([x for x in (1, 2, 4, 8) if x <= left]) if rng else size
        out.append(push(kind, r, size, last))
        left -= r
    return out


def pop(regs=1):
    return {"name": "vcix.v.i", "attrs": {"opcode": 1, "imm": 0}, "vl": 8 * regs, "regs": regs,
            "insn": (word(SPOP, rs1=0, rd=16, rs2=0), 8 * regs, 32, LMUL[regs])}


def configs():
    out = []
    for r, s, q, t in itertools.product([1, 2, 3], [1, 2], [1, 4, 16], ["fsa", "fast", "slow"]):
        out.append(dict(BASE_V6E, sau_result_entries=r, sau_score_entries=s, sau_queue_registers=q, **TIMINGS[t]))
    return out


def tile(rng, keys):
    br = rng.choice([1, 2, 4, 8])
    ops = block(rng, 0, br)
    n = rng.randint(1, 4)
    pairs = [rng.choice([1, 2, 4, 8]) for _ in range(n)]
    i = 0
    while i < n:
        if keys["sau_score_entries"] >= 2 and i + 1 < n and rng.random() < 0.3:
            a, b = pairs[i], pairs[i + 1]
            ops += block(rng, 1, a) + block(rng, 1, b) + block(rng, 2, a) + block(rng, 2, b, last=(i + 2 == n))
            i += 2
        else:
            ops += block(rng, 1, pairs[i]) + block(rng, 2, pairs[i], last=(i + 1 == n))
            i += 1
    pops, left = [], br
    while left:
        r = rng.choice([x for x in (1, 2, 4, 8) if x <= left])
        pops.append(pop(r))
        left -= r
    return ops, pops


def gen(rng, keys):
    tiles = [tile(rng, keys) for _ in range(rng.randint(1, 6))]
    seq = interleave(rng, [t[0] for t in tiles], [t[1] for t in tiles],
                     rng.randint(1, keys["sau_result_entries"] + 2))
    mut = ""
    u = rng.random()
    pushes = [j for j, a in enumerate(seq) if a["name"] == "vcix.iv"]

    def kind(a):
        return a["attrs"]["imm"] & 3
    if u < 0.04:
        seq.append(pop())
        mut = "pop_nothing"
    elif u < 0.07:
        j = pushes[rng.randrange(len(pushes))]
        seq[j] = with_bits(seq[j], 16)
        mut = "sew16"
    elif u < 0.11:
        v = [j for j in pushes if kind(seq[j]) == 2]
        del seq[v[rng.randrange(len(v))]]
        mut = "drop_v_register"
    elif u < 0.14:
        k = [j for j in pushes if kind(seq[j]) == 1]
        del seq[k[rng.randrange(len(k))]]
        mut = "drop_k_register"
    elif u < 0.17:
        q = [j for j in pushes if kind(seq[j]) == 0]
        del seq[q[rng.randrange(len(q))]]
        mut = "drop_q_register"
    elif u < 0.20:
        k = [j for j in pushes if kind(seq[j]) == 1]
        j = k[rng.randrange(len(k))]
        for x in reversed(block(None, 1, 1)):
            seq.insert(j, x)
        mut = "extra_k"
    elif u < 0.22:
        j = pushes[rng.randrange(len(pushes))]
        seq[j] = push(0, seq[j]["regs"], 1, imm=(seq[j]["attrs"]["imm"] | 3))
        mut = "kind3"
    elif u < 0.24:
        v = [j for j in pushes if kind(seq[j]) == 2]
        j = v[rng.randrange(len(v))]
        im = seq[j]["attrs"]["imm"]
        seq[j] = push(2, seq[j]["regs"], 1, imm=(im & ~12) | ((((im >> 2) & 3) + 1) % 4) << 2)
        mut = "v_size"
    elif u < 0.30:
        # two K blocks before their V blocks (K K V V), whatever sau_score_entries is
        ks = [j for j in pushes if kind(seq[j]) == 1 and (j == 0 or seq[j - 1]["attrs"]["imm"] & 3 != 1)]
        j = ks[rng.randrange(len(ks))]
        size = 1 << ((seq[j]["attrs"]["imm"] >> 2) & 3)
        blk = [x for x in seq[j:j + 64] if x["name"] == "vcix.iv"]
        n_k = 0
        while n_k < len(blk) and kind(blk[n_k]) == 1:
            n_k += 1
        seq[j:j] = block(None, 1, size) + block(None, 2, size)
        # the inserted pair's V moved after the next K block: K(new) [K(old)] V(new) ...
        ins = len(block(None, 1, size))
        vnew = seq[j + ins:j + 2 * ins]
        del seq[j + ins:j + 2 * ins]
        k_end = j + ins
        while k_end < len(seq) and seq[k_end]["name"] == "vcix.iv" and kind(seq[k_end]) == 1:
            k_end += 1
        seq[k_end:k_end] = vnew
        mut = "k_k_v_v"
    elif u < 0.32:
        v = [j for j in pushes if kind(seq[j]) == 2 and seq[j]["attrs"]["imm"] & 16]
        for j in v:
            seq[j] = push(2, seq[j]["regs"], 1, imm=seq[j]["attrs"]["imm"] & 15)
        mut = "unclosed"
    return seq, mut


def probes(keys):
    """k tiles pushed (one K/V pair each) before any pop: the results budget against the model."""
    out = []
    for size in (1, 4, 8):
        for k in range(1, keys["sau_result_entries"] + 4):
            s = []
            for _ in range(k):
                s += block(None, 0, size) + block(None, 1, size) + block(None, 2, size, last=True)
            out.append((("regs", size, "tiles", k), s + [pop(1) for _ in range(k * size)]))
    return out


def latency(keys):
    return [(("regs", r, "pairs", n), block(None, 0, r) + sum([block(None, 1, r) + block(None, 2, r, last=(i + 1 == n))
                                                              for i in range(n)], []) + [pop(r)])
            for r in (1, 4, 8) for n in (1, 4)]
