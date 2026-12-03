"""declcheck spec: the v6e EUP (tpu::Sfu sfu_push / sfu_pop) as the declaration generic_sched/units/eup.py names its ops.
Test code: names its unit on purpose (the oracle's input). Encodings: examples/tpu/sfu.hpp; to_vcix writes the same."""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_keys import BASE_RDU  # noqa: E402  (a superset of the v6e keys: the EUP of libtpurdu.so too)
from speckit import LMUL, interleave, with_bits, word  # noqa: E402

SFU_PUSH, SFU_POP = 0x2E00005B, 0x0C00405B


def push(regs, bits=32):
    return {"name": "pytorchsim_tpu.eup.push", "regs": regs, "bits": bits, "vl": 8 * regs,
            "insn": (word(SFU_PUSH, rd=0, rs2=8), 8 * regs, bits, LMUL[regs])}


def pop(regs, bits=32):
    return {"name": "pytorchsim_tpu.eup.pop", "regs": regs, "bits": bits, "vl": 8 * regs,
            "insn": (word(SFU_POP, rd=16), 8 * regs, bits, LMUL[regs])}


def configs():
    return [dict(BASE_RDU, tpu_sfu_queue_registers=q, tpu_sfu_latency_cycles=L)
            for q, L in itertools.product([1, 2, 3, 4, 8, 16], [1, 2, 3, 4, 8, 10, 30])]


def gen(rng, keys):
    mut = ""
    n = rng.randint(1, 10)
    sizes = [rng.choice([1, 1, 2, 2, 4, 8]) for _ in range(n)]
    pushes = [[push(r)] for r in sizes]
    pops = [[pop(r)] for r in sizes]
    if rng.random() < 0.15:     # pops of another size than the pushes (registers pooled)
        tot = sum(sizes)
        ps = []
        while tot:
            r = rng.choice([x for x in (1, 2, 4, 8) if x <= tot])
            ps.append(r)
            tot -= r
        pushes = [[push(r) for r in sizes]]
        pops = [[pop(r) for r in ps]]
    seq = interleave(rng, pushes, pops, rng.randint(1, 12))
    u = rng.random()
    if u < 0.05:
        seq.append(pop(rng.choice([1, 2])))
        mut = "pop_nothing"
    elif u < 0.08:
        i = rng.randrange(len(seq))
        seq[i] = with_bits(seq[i], 16)
        mut = "sew16_" + seq[i]["name"].rsplit(".", 1)[1]
    elif u < 0.11:
        seq = seq[:-1]
        mut = "pop_missing"
    return seq, mut


def probes(keys):
    q = keys["tpu_sfu_queue_registers"]
    return [(("r", r), [push(r) for _ in range(k)] + [pop(r) for _ in range(k)])
            for r in (1, 2, 4, 8) for k in range(1, (3 * q + 8) // r + 3)]


def latency(keys):
    return [(("r", r), [push(r), pop(r)]) for r in (1, 2, 4, 8)]
