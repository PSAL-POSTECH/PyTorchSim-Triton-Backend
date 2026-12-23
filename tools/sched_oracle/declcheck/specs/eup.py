"""declcheck spec: the v6e special-function unit (tpu::Sfu: sfu_push / sfu_pop, and the special functions verf .. vexp)
as the declaration generic_sched/units/eup.py names its ops -- a special function by its dialect op
(pytorchsim_tpu.sfu.<function>) or, GENERIC of them, as the generic call's instruction (vcix.v.iv, opcode and imm).
Test code: names its unit on purpose (the oracle's input). Encodings: examples/tpu/sfu.hpp; to_vcix writes the same.

Specials are put anywhere among the pushes and pops (SPECIALS a sequence, of 1..8 registers, 16 or 32 bits): where
more registers are pushed and not popped than the output queue holds the declaration refuses them (the model may hang
there, or not: AGREE_REFUSE or CONSERVATIVE). Mutations: a special of 8-bit elements (the model faults), a 64-bit one
(the model faults unless the function is vlog / vatan)."""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_keys import BASE_RDU  # noqa: E402  (a superset of the v6e keys: the EUP of libtpurdu.so too)
from speckit import LMUL, interleave, with_bits, word  # noqa: E402

SFU_PUSH, SFU_POP = 0x2E00005B, 0x0C00405B
# sfu.hpp VERF .. VEXP: (match, opcode, field or None when the mask reads no field)
SPECIAL = {"erf": (0x2000305B, 0, None), "tanh": (0x2400305B, 1, None), "sin": (0x2800305B, 2, 0),
           "cos": (0x2800B05B, 2, 1), "log": (0x2801305B, 2, 2), "atan": (0x2801B05B, 2, 3),
           "exp": (0x2C00305B, 3, None)}
WIDE = ("log", "atan")
GENERIC = 0.5
SPECIALS = (0, 0, 1, 1, 2, 3, 5)
PUSHES = ("pytorchsim_tpu.eup.push", "pytorchsim_tpu.eup.pop")


def push(regs, bits=32):
    return {"name": "pytorchsim_tpu.eup.push", "regs": regs, "bits": bits, "vl": 8 * regs,
            "insn": (word(SFU_PUSH, rd=0, rs2=8), 8 * regs, bits, LMUL[regs])}


def pop(regs, bits=32):
    return {"name": "pytorchsim_tpu.eup.pop", "regs": regs, "bits": bits, "vl": 8 * regs,
            "insn": (word(SFU_POP, rd=16), 8 * regs, bits, LMUL[regs])}


def special(fn, regs, bits=32, generic=False, imm=0):
    """A special function of `regs` registers of `bits`-bit elements (vl: the registers' elements, 256-bit ones).
    `imm`: the field at 19:15 of a function whose mask reads none (any value: the model ignores it)."""
    match, opcode, field = SPECIAL[fn]
    f = field if field is not None else imm & 31
    vl = (256 // bits) * regs
    insn = (word(match & ~(31 << 15), rs1=f, rd=16, rs2=8), vl, bits, LMUL[regs])
    if generic:
        return {"name": "vcix.v.iv", "attrs": {"opcode": opcode, "imm": f - 32 if f & 16 else f}, "regs": regs,
                "bits": bits, "vl": None, "insn": insn}
    return {"name": "pytorchsim_tpu.sfu." + fn, "attrs": {}, "regs": regs, "bits": bits, "vl": None, "insn": insn}


def _special(rng, bits=None):
    fn = rng.choice(sorted(SPECIAL))
    return special(fn, rng.choice([1, 1, 2, 4, 8]), bits or rng.choice([32, 32, 16]), rng.random() < GENERIC,
                   rng.randint(-16, 15))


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
    for _ in range(rng.choice(SPECIALS)):
        seq.insert(rng.randint(0, len(seq)), _special(rng))
    u = rng.random()
    if u < 0.05:
        seq.append(pop(rng.choice([1, 2])))
        mut = "pop_nothing"
    elif u < 0.08:
        i = rng.choice([j for j, a in enumerate(seq) if a["name"] in PUSHES])
        seq[i] = with_bits(seq[i], 16)
        mut = "sew16_" + seq[i]["name"].rsplit(".", 1)[1]
    elif u < 0.11:
        seq = seq[:-1]
        mut = "pop_missing"
    elif u < 0.14:
        seq.insert(rng.randint(0, len(seq)), _special(rng, 8))
        mut = "special_sew8"
    elif u < 0.17:
        fn = rng.choice(sorted(SPECIAL))
        seq.insert(rng.randint(0, len(seq)), special(fn, rng.choice([1, 2]), 64, rng.random() < GENERIC))
        mut = "special_64_" + ("wide" if fn in WIDE else "narrow")
    return seq, mut


def tags(keys, seq):
    """'special': the sequence holds a special function; 'special_over_queue': one of them meets more registers
    pushed and not popped than the output queue holds (where the declaration refuses it)."""
    held, out = 0, []
    for a in seq:
        if a["name"] == "pytorchsim_tpu.eup.push":
            held += a["regs"]
        elif a["name"] == "pytorchsim_tpu.eup.pop":
            held -= a["regs"]
        else:
            if "special" not in out:
                out.append("special")
            if held > keys["tpu_sfu_queue_registers"] and "special_over_queue" not in out:
                out.append("special_over_queue")
    return out


def probes(keys):
    q = keys["tpu_sfu_queue_registers"]
    return [(("r", r), [push(r) for _ in range(k)] + [pop(r) for _ in range(k)])
            for r in (1, 2, 4, 8) for k in range(1, (3 * q + 8) // r + 3)]


def latency(keys):
    out = [(("r", r), [push(r), pop(r)]) for r in (1, 2, 4, 8)]
    # the special functions alone: one, and two back to back (the second's registers enter after the first's)
    for fn in ("exp", "sin", "log"):
        for r in (1, 2, 4, 8):
            for bits in (16, 32):
                out.append(((fn, r, bits, 1), [special(fn, r, bits)]))
                out.append(((fn, r, bits, 2), [special(fn, r, bits), special(fn, r, bits, generic=True)]))
    return out
