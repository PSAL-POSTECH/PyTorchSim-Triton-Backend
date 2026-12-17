"""Helpers shared by the declcheck test specs: the VCIX word fields and a group interleaver. Test code."""

LMUL = {1: 0, 2: 1, 4: 2, 8: 3}


def word(match, rs1=0, rd=0, rs2=0):
    """A VCIX word: the encoding's match with the fields 19:15 (rs1), 11:7 (rd), 24:20 (rs2)."""
    return match | ((rs1 & 31) << 15) | ((rd & 31) << 7) | ((rs2 & 31) << 20)


def interleave(rng, pushes, pops_of, depth):
    """Program order of groups: push group k, and its pops somewhere after it, with at most `depth` groups pushed
    and not fully popped (random up to depth). pops_of[k]: the pops of group k (in order)."""
    seq, pend, k = [], [], 0
    while k < len(pushes) or pend:
        can_push = k < len(pushes) and len(pend) < depth
        if can_push and (not pend or rng.random() < 0.55):
            seq.extend(pushes[k])
            pend.append(list(pops_of[k]))
            k += 1
        else:
            seq.append(pend[0].pop(0))
            if not pend[0]:
                pend.pop(0)
    return seq


def with_bits(op, bits):
    """The op with another element width (its SEW in the word too)."""
    a = dict(op)
    ins = list(a["insn"])
    ins[2] = bits
    a["insn"] = tuple(ins)
    a["bits"] = bits
    return a
