"""declcheck spec: the TPU's misc unit (tpu::Misc compute instructions: vlane_idx, pack, unpack_lo / unpack_hi, minimum,
maximum) as generic_sched/units/misc.py names its ops -- the dialect's (pytorchsim_tpu.misc.*), and for vlane_idx
and the unpacks, GENERIC of them, the generic call's instructions (vcix.v.i 0, vcix.v.iv 2 with imm 8 / 9). All are
"pure": the declaration says each is taken in every state, leaves nothing, is ready 1 cycle after its issue and
takes 1 / tpu_misc_issue_width of the unit's issue. The model must finish every sequence (no gate failure), the exit
test must find nothing left, and timing.tsv sets the declared timing beside the model's. Test code: names its unit
on purpose. Encodings: examples/tpu/misc.hpp:24-42."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_keys import BASE_V6E  # noqa: E402
from speckit import LMUL, word  # noqa: E402

# name: (match, generic instruction (op, opcode, imm) or None, 2 sources)
OPS = {"lane_idx": (0x0000305B, ("vcix.v.i", 0, 0), False),
       "pack": (0x2800005B, None, True),
       "unpack_lo": (0x2804305B, ("vcix.v.iv", 2, 8), False),
       "unpack_hi": (0x2804B05B, ("vcix.v.iv", 2, 9), False),
       "minimum": (0x2000005B, None, True),
       "maximum": (0x2400005B, None, True)}
GENERIC = 0.4
REPEAT = 4          # few configurations: more sequences each


def op(name, regs, generic=False):
    match, ins, two = OPS[name]
    vl = 8 * regs
    insn = (word(match, rs1=4 if two else 0, rd=16, rs2=8), vl, 32, LMUL[regs])
    if generic and ins:
        form, opcode, imm = ins
        return {"name": form, "attrs": {"opcode": opcode, "imm": imm - 32 if imm & 16 else imm}, "regs": regs,
                "vl": vl, "insn": insn}
    return {"name": "pytorchsim_tpu.misc." + name, "attrs": {}, "regs": regs, "vl": vl, "insn": insn}


def configs():
    return [dict(BASE_V6E, tpu_misc_issue_width=w) for w in (1, 2, 3, 4)] + [dict(BASE_V6E)]


def gen(rng, keys):
    seq = [op(rng.choice(sorted(OPS)), rng.choice([1, 1, 2, 4, 8]), rng.random() < GENERIC)
           for _ in range(rng.randint(1, 16))]
    return seq, ""


def latency(keys):
    out = []
    for name in sorted(OPS):
        for r in (1, 8):
            out.append(((name, r, 1), [op(name, r)]))
            out.append(((name, r, 4), [op(name, r, generic=k % 2 == 1) for k in range(4)]))
    return out
