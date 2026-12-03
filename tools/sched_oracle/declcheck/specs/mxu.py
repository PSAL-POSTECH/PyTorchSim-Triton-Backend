"""declcheck spec: the v6e matrix unit (tpu::Mxu, array 0) as generic_sched/units/mxu.py names its ops. Encodings:
examples/tpu/mxu.hpp (to_vcix writes the same fields). Test code: names its unit on purpose."""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_keys import BASE_V6E  # noqa: E402
from speckit import interleave, word  # noqa: E402

MATMUL, MPUSH, PREP, VPOP = 0x2200305B, 0x2600305B, 0x2A00305B, 0x0800305B


def prep(vl, fmt, inputs):
    return {"name": "pytorchsim_tpu.mxu.prep", "attrs": {"format": fmt, "input": inputs}, "vl": vl,
            "insn": (word(PREP, rs1=fmt | (4 if inputs else 0), rd=0, rs2=8), vl, 32, 0)}


def wpush(vl, fmt, half=1):
    return {"name": "pytorchsim_tpu.mxu.push", "attrs": {"format": fmt, "second_half": half == 2}, "vl": vl,
            "insn": (word(MPUSH, rs1=fmt | (0x08 if half == 1 else 0x10), rd=0, rs2=8), vl, 32, 0)}


def matmul(vl, fmt, latch):
    return {"name": "pytorchsim_tpu.mxu.matmul", "attrs": {"format": fmt, "latch": latch}, "vl": vl,
            "insn": (word(MATMUL, rs1=fmt | (4 if latch else 0), rd=0, rs2=8), vl, 32, 0)}


def pop(vl, upper):
    return {"name": "pytorchsim_tpu.mxu.pop", "attrs": {"upper": upper, "format": 0}, "vl": vl,
            "insn": (word(VPOP, rs1=4 if upper else 0, rd=16, rs2=0), vl, 32, 0)}


def configs():
    # queues of 4 entries and more: the model refuses fewer (mxu.hpp:63, LINE_ROWS: a word of four rows needs 4)
    return [dict(BASE_V6E, tpu_mxu_queue_entries=q, tpu_mxu_delay_cycles=d, tpu_mxu_issue_slots=s,
                 tpu_mxu_word_a_cycle=w)
            for q, d, s, w in itertools.product([4, 8, 16, 32, 64, 512], [1, 3, 20, 187], [1, 2], [1, 0])]


def _rows(a):
    return a["vl"] * (2 if a["attrs"]["format"] & 3 else 1)


def tags(keys, seq):
    """rows_gt_queue: some vmatmul puts more rows than the input queue holds."""
    q = keys["tpu_mxu_queue_entries"]
    return ["rows_gt_queue"] if any(a["name"].endswith("matmul") and _rows(a) > q for a in seq) else []


def gen(rng, keys):
    mut = ""
    fmt = rng.choice([3, 3, 3, 0])
    kvl = rng.choice([1, 2, 4, 8])                       # weight rows of the push
    seq = [prep(kvl, fmt, False), wpush(kvl, fmt, 1)]
    pushes, pops = [], []
    for k in range(rng.randint(1, 8)):
        vl = rng.choice([1, 2, 4, 8, 16])
        rows = vl * (2 if fmt else 1)
        pv = rng.choice([v for v in (1, 2, 4, 8, 16) if rows % v == 0 and v <= rows])
        pushes.append([prep(vl, fmt, True), matmul(vl, fmt, k == 0)])
        pp = []
        for _ in range(rows // pv):
            pp += [pop(pv, False), pop(pv, True)]
        pops.append(pp)
    seq += interleave(rng, pushes, pops, rng.randint(1, 8))
    mm = [i for i, a in enumerate(seq) if a["name"].endswith("matmul")]
    u = rng.random()
    if u < 0.05:
        seq.append(pop(rng.choice([1, 2]), False))
        mut = "pop_nothing"
    elif u < 0.09:
        # two vmatpreps of the inputs in a row (the second waits while the first is held)
        i = mm[rng.randrange(len(mm))]
        seq.insert(i, dict(seq[i - 1]))
        mut = "prep_twice"
    elif u < 0.12:
        seq = seq[:-1]
        mut = "pop_missing"
    elif u < 0.15:
        # a vmatmul with no vmatprep of its inputs before it
        i = mm[rng.randrange(len(mm))]
        del seq[i - 1]
        mut = "prep_missing"
    elif u < 0.18:
        # a vmatprep of other rows than its vmatmul's
        i = mm[rng.randrange(len(mm))]
        p = seq[i - 1]
        vl2 = p["vl"] * 2 if p["vl"] < 16 else p["vl"] // 2
        seq[i - 1] = prep(vl2, p["attrs"]["format"], True)
        mut = "prep_rows"
    elif u < 0.20:
        # the weights' vmatpush dropped: nothing to latch
        del seq[1]
        mut = "push_missing"
    return seq, mut


def probes(keys):
    q = keys["tpu_mxu_queue_entries"]
    if q > 64:
        return []
    out = []
    for vl in (1, 4, 8, 16):
        for k in range(1, (3 * q) // (2 * vl) + 4):
            rows = vl * 2
            s = [prep(1, 3, False), wpush(1, 3, 1)]
            for j in range(k):
                s += [prep(vl, 3, True), matmul(vl, 3, j == 0)]
            for j in range(k):
                s += [pop(rows, False), pop(rows, True)]
            out.append((("vl", vl), s))
    return out


def latency(keys):
    return [(("vl", vl), [prep(1, 3, False), wpush(1, 3, 1), prep(vl, 3, True), matmul(vl, 3, True),
                          pop(2 * vl, False), pop(2 * vl, True)]) for vl in (1, 4, 8, 16)]
