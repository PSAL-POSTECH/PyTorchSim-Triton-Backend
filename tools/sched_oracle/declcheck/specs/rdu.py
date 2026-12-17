"""declcheck spec: the example reduce unit (rdu::Rdu, tools/sched_oracle/rdu_model/rdu.hpp) as generic_sched/units/rdu.py names its ops (generic vcix
calls sf.vc.iv 3 / sf.vc.v.i 1, abstract ops named by their VCIX dialect op with opcode and fields). Test code: names its unit on purpose."""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_keys import BASE_RDU  # noqa: E402
from speckit import LMUL, interleave, with_bits, word  # noqa: E402

RPUSH, RPOP = 0x2E00305B, 0x0400305B


def push(regs, imm, bits=32):
    return {"name": "vcix.iv", "attrs": {"opcode": 3, "imm": imm, "rd": 0}, "regs": regs, "bits": bits, "vl": 8 * regs,
            "insn": (word(RPUSH, rs1=imm, rd=0, rs2=8), 8 * regs, bits, LMUL[regs])}


def pop():
    return {"name": "vcix.v.i", "attrs": {"opcode": 1, "imm": 0, "rs2": 0}, "vl": 2, "insn": (word(RPOP, rs1=0, rd=16, rs2=0), 2, 32, 0)}


def configs():
    return [dict(BASE_RDU, rdu_result_entries=r, rdu_queue_registers=q, rdu_latency_cycles=L)
            for r, q, L in itertools.product([1, 2, 3, 4], [1, 2, 4, 16], [1, 2, 5, 24, 96])]


def gen(rng, keys):
    mut = ""
    pushes, pops = [], []
    for _ in range(rng.randint(1, 10)):
        imm = rng.choice([0, 1, 2, 3, 4])
        left, grp = 1 << imm, []
        while left:
            r = rng.choice([x for x in (1, 2, 4, 8) if x <= left])
            grp.append(push(r, imm))
            left -= r
        pushes.append(grp)
        pops.append([pop()])
    seq = interleave(rng, pushes, pops, rng.randint(1, keys["rdu_result_entries"] + 3))
    u = rng.random()
    if u < 0.05:
        seq.append(pop())
        mut = "pop_nothing"
    elif u < 0.08:
        i = [j for j, a in enumerate(seq) if a["name"] == "vcix.iv"]
        j = i[rng.randrange(len(i))]
        seq[j] = with_bits(seq[j], 16)
        mut = "sew16"
    elif u < 0.12:
        i = [j for j, a in enumerate(seq) if a["name"] == "vcix.iv" and (1 << a["attrs"]["imm"]) > a["regs"]]
        if i:
            del seq[i[rng.randrange(len(i))]]
            mut = "group_open"
    return seq, mut


def probes(keys):
    out = []
    for r, imm in ((1, 0), (2, 2), (8, 3)):
        for k in range(1, keys["rdu_result_entries"] + keys["rdu_queue_registers"] // max(1, min(r, 1 << imm)) + 4):
            s = []
            for _ in range(k):
                left = 1 << imm
                while left:
                    s.append(push(min(r, left), imm))
                    left -= min(r, left)
            out.append((("r", r, "imm", imm), s + [pop() for _ in range(k)]))
    return out


def latency(keys):
    return [(("r", r), [push(r, {1: 0, 2: 1, 4: 2, 8: 3}[r]), pop()]) for r in (1, 2, 4, 8)]
