"""declcheck spec: the v6e cross-lane unit (tpu::Xlu) as generic_sched/units/xlu.py names its ops: the dialect's, and
(GENERIC of them) the instructions of the generic call, xlu_push sf.vc.iv 3 with its field as the signed imm the op
carries and xlu_pop sf.vc.v.i 1. Encodings: examples/tpu/xlu.hpp and to_vcix.XLU_FIELDS. Test code: names its unit
on purpose."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_keys import BASE_V6E  # noqa: E402
from speckit import word  # noqa: E402

XPUSH, XSET, XRED, XPOP = 0x2E00305B, 0xAE00305B, 0xAA00305B, 0x0400305B
FIELD = {"permute": (2 << 3) | 0, "gather": (0 << 3) | 4 | 1, "transpose": (0 << 3) | 4 | 0}
RED = {"max": 0, "sum": 1, "min": 2}
REPEAT = 8          # few configurations: more sequences each
GENERIC = 0.3       # the share of pushes and pops named as the generic call's instructions


def _simm5(field):
    return field - 32 if field & 0x10 else field


def push(mode, vl, generic=False):
    insn = (word(XPUSH, rs1=FIELD[mode], rd=0, rs2=8), vl, 32, 0)
    if generic:
        return {"name": "vcix.iv", "attrs": {"opcode": 3, "imm": _simm5(FIELD[mode]), "rd": 0}, "vl": vl, "insn": insn}
    return {"name": "pytorchsim_tpu.xlu.push", "attrs": {"mode": mode}, "vl": vl, "insn": insn}


def set_pattern(vl):
    return {"name": "pytorchsim_tpu.xlu.set_pattern", "attrs": {}, "vl": vl,
            "insn": (word(XSET, rs1=0, rd=0, rs2=8), vl, 32, 0)}


def reduce(kind, vl, bits=32):
    return {"name": "pytorchsim_tpu.xlu.push_reduce", "attrs": {"kind": kind}, "vl": vl, "bits": bits,
            "insn": (word(XRED, rs1=RED[kind], rd=0, rs2=8), vl, bits, 0)}


def pop(vl, field=0, generic=False):
    insn = (word(XPOP, rs1=field, rd=16, rs2=0), vl, 32, 0)
    if generic:
        return {"name": "vcix.v.i", "attrs": {"opcode": 1, "imm": _simm5(field), "rs2": 0}, "vl": vl, "insn": insn}
    return {"name": "pytorchsim_tpu.xlu.pop", "attrs": {}, "vl": vl, "insn": insn}


def configs():
    return [dict(BASE_V6E, tpu_xlu_queue_entries=q, tpu_xlu_latency_cycles=L, tpu_xlu_move_latency_cycles=ML,
                 tpu_xlu_elements_per_cycle=w, tpu_xlu_issue_per_cycle=iss, vpu_num_lanes=lanes)
            for q, L, ML, w, iss, lanes in [(4, 1, 1, 1, 1, 8), (8, 2, 1, 2, 2, 8), (16, 10, 3, 4, 1, 16),
                                            (32, 3, 2, 16, 2, 8), (256, 137, 123, 16, 2, 128), (16, 1, 1, 16, 1, 128),
                                            (64, 5, 9, 8, 2, 32), (2, 1, 1, 1, 1, 8)]]


def gen(rng, keys):
    mut = ""
    lanes = keys["vpu_num_lanes"]
    seq = []
    for _ in range(rng.randint(1, 5)):
        kind = rng.choice(["permute", "gather", "transpose", "reduce", "reduce"])
        vls = [rng.choice([1, 2, 4, 8, 16, 32]) for _ in range(rng.randint(1, 4))]
        n = sum(vls)
        if kind == "reduce":
            rk = rng.choice(["max", "sum", "min"])
            seq += [reduce(rk, v) for v in vls]
            out = n
        else:
            if kind == "permute" or rng.random() < 0.2:
                seq.append(set_pattern(rng.choice([n, n, 8])))
            seq += [push(kind, v, rng.random() < GENERIC) for v in vls]
            out = lanes if kind != "permute" else n
        take = out if rng.random() < 0.8 else rng.randint(1, out)
        while take:
            v = rng.choice([x for x in (1, 2, 4, 8, 16, 32, 64, 128) if x <= take])
            seq.append(pop(v, generic=rng.random() < GENERIC))
            take -= v
    u = rng.random()
    if u < 0.05:
        seq.append(pop(rng.choice([1, 4])))
        mut = "pop_extra"
    elif u < 0.10:
        # a push of another kind on an open tile
        i = [j for j, a in enumerate(seq) if "push" in a["name"] or a["name"] == "vcix.iv"]
        if i:
            j = i[rng.randrange(len(i))]
            seq.insert(j + 1, reduce("sum", 4) if "reduce" not in seq[j]["name"] else push("gather", 4))
            mut = "kind_mix"
    elif u < 0.13:
        seq = [a for a in seq if not a["name"].endswith("set_pattern")]
        mut = "no_pattern"
    elif u < 0.16:
        # a set_pattern moved behind the first push it was for
        i = [j for j in range(len(seq) - 1) if seq[j]["name"].endswith("set_pattern")
             and seq[j + 1]["name"] in ("pytorchsim_tpu.xlu.push", "vcix.iv")]
        if i:
            j = i[rng.randrange(len(i))]
            seq[j], seq[j + 1] = seq[j + 1], seq[j]
            mut = "pattern_late"
    return seq, mut


def latency(keys):
    out = []
    for mode, vl in (("gather", 8), ("transpose", 32), ("permute", 16), ("reduce", 8), ("reduce", 64)):
        if mode == "reduce":
            out.append(((mode, vl), [reduce("sum", vl), pop(vl)]))
        elif mode == "permute":
            out.append(((mode, vl), [set_pattern(vl), push(mode, vl), pop(vl)]))
        else:
            out.append(((mode, vl), [push(mode, vl), pop(min(vl, keys["vpu_num_lanes"]))]))
    return out
