"""order_check on two machine IR texts: what an order of the instructions may change it lets pass, and each thing it may
not is reported. A checker that misses one would call a wrong kernel right.
    python3 tests/passes/order_check_cases.py        exit 0 iff every case holds"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from pytorchsim_triton_compiler.contract import target  # noqa: E402
from runtime import order_check  # noqa: E402
from runtime.mir_text import (CALL, CFG, WAIT, add, compare, exchange, exchanged, exp, exp_result, group,  # noqa: E402
                              load, narrow, reload, select, spill, splat, store, tanh, text, weights)

V6E = target.load("tpuv6e")     # the machine the texts are for
HELD = [group(n, 8) for n in (0, 8, 16, 24)]    # by every register, whether something in front wrote it or not


def _found(given, ordered, **frame):
    return order_check.differences(text((given, (), *HELD), **frame), text((ordered, (), *HELD), **frame), V6E)


GIVEN = [load(8), load(10, 64), add(12, 8, 10), store(12), add(14, 8, 8), store(14, 64)]


def work_that_shares_nothing_may_change_places():
    """Breaks if an order that computes the same is reported."""
    a, b, c, d, e, f = GIVEN
    return not _found(GIVEN, GIVEN) and not _found(GIVEN, [a, e, b, f, c, d])


def a_value_may_lie_in_another_register():
    a, b, _, _, _, f = GIVEN
    return not _found(GIVEN, [a, b, add(14, 8, 8), add(20, 8, 10), f, store(20)])


def a_reader_before_its_writer_is_reported():
    a, b, c, d, e, f = GIVEN
    return _found(GIVEN, [a, c, b, d, e, f]) and _found(GIVEN, [a, b, d, c, e, f])


def a_register_written_before_its_last_reader_is_reported():
    """Breaks if a value is overwritten unseen, all of it or one register of its two."""
    a, b, c, d, e, f = GIVEN
    half = "renamable $v9 = PseudoVID_V_M1 undef renamable $v9, " + CFG + ", 1 /* ta, mu */"
    given = [a, b, c, d, e, f, half, "PseudoRET implicit $v9"]
    return (_found(GIVEN, [a, b, add(8, 8, 10), store(8), e, f])
            and _found(given, [a, b, half, c, d, e, f, "PseudoRET implicit $v9"]))


def a_mask_written_before_its_reader_is_reported():
    given = [load(8), load(10, 64), compare(0, 8, 10), select(12, 8, 10), compare(0, 10, 8), select(14, 8, 10),
             store(12), store(14, 64)]
    a, b, c, d, e, f, g, h = given
    return not _found(given, [a, b, c, d, e, f, h, g]) and _found(given, [a, b, c, e, d, f, g, h])


def accesses_of_the_same_bytes_keep_their_order():
    """Breaks if a load passes a store of its bytes, or of half of them, or of an object not said."""
    masked = f"PseudoVSE32_V_M2_MASK renamable $v8m2, %2, $v0, {CFG} :: (store unknown-size into @b, align 4)"

    def may_pass(stored, loaded):
        return not _found([stored, loaded, store(10, 256)], [loaded, stored, store(10, 256)])

    def of_b(at):
        return load(10).replace("@a + 0", f"@b + {at}")
    return (all(may_pass(s, of_b(64)) and not may_pass(s, of_b(32)) for s in (store(8), masked))
            and not may_pass(store(8).replace("@b + 0", "%ir.5"), load(10))
            and _found([store(8), store(10)], [store(10), store(8)]))


def nothing_passes_a_wait_or_a_call():
    """Breaks if work moved into another tile is not seen, though its result is the same."""
    a, b, c, d, e, f = GIVEN
    return all(_found([a, b, c, over, d, e, f], other) for over in (WAIT, CALL)
               for other in ([a, b, over, c, d, e, f], [a, b, c, d, over, e, f]))


def a_unit_is_given_the_same_in_the_same_order():
    """Breaks if two pushes of a unit may change places, or a pop and its push. Two units may pass each other, and a pop
    and a push of data it does not take."""
    given = [exp(8), weights(10), exp(12), exp_result(14), exp_result(16), store(14), store(16, 64)]
    a, w, b, c, d, e, f = given
    return (not _found(given, [w, a, b, c, d, e, f]) and _found(given, [b, w, a, c, d, e, f])
            and not _found(given, [a, w, c, b, d, e, f]) and _found(given, [a, w, c, d, b, e, f])
            and _found(given, [a, w, b, c, d, store(16), store(14, 64)]))


def a_unit_over_its_room_is_reported():
    """Breaks if a unit may be given more than its queues hold, four pushes of eight registers, whatever fills it: the
    block, or the block before it on any way into it; or a special function may be behind more than one queue holds."""
    push, pops = exp(8, 8), [i for n in range(3) for i in (exp_result(16, 8), store(16, 256 * n, registers=8))]

    def found(given, ordered, *ways):
        def of(last):
            return text(([splat(8, 8), "BNE %5, $x0, %bb.1"], range(1, len(ways) + 1)),
                        *((way, (len(ways) + 1,), *HELD) for way in ways), (last, (), *HELD))
        return order_check.differences(of(given), of(ordered), V6E)
    one, two = [push, push, *pops[:2], push, *pops[2:]], [push, push, push, *pops]
    special = [push, push, tanh(24, 26), push, *pops, store(24)]
    return (not found(one, two, [push]) and found(one, two, [push, push])
            and not found(one, two, [], [push]) and found(one, two, [], [push, push])
            and found(one, two, [push, push], []) and found([push, push, *one], [push, push, *two], [])
            and found(special, [push, push, push, special[2], *special[4:]], []))


def an_exchange_of_other_values_is_reported():
    """Breaks if a push may join the exchange in front, or may not pass the pops of what is left of it."""
    given = [exchange(8), exchanged(10), exchanged(12), exchange(14), exchanged(16), store(10), store(12, 64),
             store(16, 128)]
    a, b, c, d, *rest = given
    return not _found(given, given) and _found(given, [a, d, b, c, *rest]) and not _found(given, [a, b, d, c, *rest])


def another_length_or_width_is_reported():
    a, b, _, d, e, f = GIVEN
    return all(_found(GIVEN, [a, b, add(12, 8, 10, cfg), d, e, f])
               for cfg in ("8 /* vl */, 5 /* e32 */", "-1 /* vl=VLMAX */, 4 /* e16 */"))


def work_lost_or_done_twice_is_reported():
    a, b, c, d, e, f = GIVEN
    return _found(GIVEN, [a, b, c, d, f]) and _found(GIVEN, [a, b, c, c, d, e, f]) and _found([a, b], [a])


def an_address_is_the_one_it_was():
    """Breaks if an address made again is not compared, or is not known for the same one."""
    def made(name, byte, label=0):
        return [f"%{name}9:gpr = AUIPC target-flags(riscv-pcrel-hi) @b + {byte & ~4095}, "
                f"pre-instr-symbol <mcsymbol .L{label}>",
                f"%{name}8:gprnox0 = ADDI %{name}9, target-flags(riscv-pcrel-lo) <mcsymbol .L{label}>",
                f"%{name}:gprnox0 = ADDI %{name}8, {byte & 4095}"]
    given = [*made(2, 64), load(8), store(8, 64)]
    high, low, added = made(7, 64)
    use = store(8, 64, address="%7")
    return (not _found(given, [load(8), high, low, added, use]) and _found(given, [load(8), low, high, added, use])
            and _found(given, [load(8), *made(7, 96), use]))


def a_register_read_in_a_later_block_keeps_its_value():
    """Breaks if what a block, or the next trip of a loop, reads is not compared where the one before ends."""
    a, b, c, d, e, f = GIVEN
    loop = "BNE %5, $x0, %bb.1"

    def found(first, body):
        given, other = (text((one, (1,)), (two, (1, 2), *HELD), ([store(10, 128)], (), *HELD))
                        for one, two in (([a, b], [c, d, add(8, 12, 12), loop]), (first, body)))
        return order_check.differences(given, other, V6E)
    return (not found([b, a], [c, add(8, 12, 12), d, loop])
            and found([a, load(20, 64)], [c, d, add(8, 12, 12), loop])
            and found([a, b], [c, d, add(16, 12, 12), loop]))


def a_slot_may_lie_elsewhere_and_keeps_its_value():
    """Breaks if two values kept at once in the same rows are not reported, in a block or over a loop's edge."""
    def one_object(rows, blocks, *first):
        """`blocks` with the slots 0 and 1 at the bytes `first` of one object of `rows` registers."""
        moved = [["%8:gpr = ADDI %stack.0, 0"] + [f"%{90 + s}:gprnox0 = ADDI %8, {b}" for s, b in enumerate(first)]
                 + [re.sub(r"%stack\.(\d)", lambda m: f"%stack.0 + {first[int(m[1])]}",
                           re.sub(r"%stack\.(\d) ::", r"%9\1 ::", i)) for i in lines] for lines, _ in blocks]
        return text(*((lines, to) for lines, (_, to) in zip(moved, blocks)), slots=(rows,))

    def found(blocks, ordered, rows, *first):
        return order_check.differences(text(*blocks, slots=(2, 2)), one_object(rows, ordered, *first), V6E)
    a, b, c, d, e, f, g, h = given = [load(8), load(10, 64), spill(8, 0), spill(10, 1), reload(12, 0),
                                      reload(14, 1), store(12), store(14, 64)]
    one, apart = [(given, ())], [([a, b, c, e, g, d, f, h], ())]
    loop = [([a, b, c, d], (1,)), ([e, g, load(16), spill(16, 1), f, h, "BNE %5, $x0, %bb.1"], (1, 2)), ([], ())]
    return (not found(one, one, 4, 0, 64) and not found(one, apart, 2, 0, 0) and not found(loop, loop, 4, 0, 64)
            and all(found(one, one, *at) for at in ((2, 0, 0), (4, 0, 32), (4, 0, 96))) and found(loop, loop, 2, 0, 0))


def an_address_of_a_slot_is_made_before_its_use():
    """Breaks if an access of a slot through a register that does not hold its address yet passes for one of it."""
    given = [load(8), spill(8, 0), reload(12, 0), store(12)]
    made = "%8:gpr = ADDI %stack.0, 0"
    a, b, c, d = (i.replace("%stack.0 ::", "%8 ::") for i in given)

    def found(ordered):
        return order_check.differences(*(text((t, (), *HELD), slots=(2,)) for t in (given, ordered)), V6E)
    return not found([a, made, b, c, d]) and found([a, b, made, c, d]) and found([a, b, c, made, d])


def a_slot_nothing_was_stored_to_may_be_copied():
    """Breaks if registers loaded from it are reported where another slot takes them, or are not where an op does."""
    def found(last):
        t = text(([load(8), spill(8, 0), reload(12, 1), last], (), *HELD), slots=(2, 2, 2))
        return order_check.differences(t, t, V6E)
    return not found(spill(12, 2)) and found(store(12))


def registers_an_encoding_does_not_allow_are_reported():
    """Breaks if what llc prints and never asks for again goes unseen: a result apart from the operand tied to it, over
    a wider or a narrower operand, over any where it is written first, in the mask it reads, at an odd register; and a
    mask past v15."""
    def bad(line, *more):
        return order_check.misplaced(order_check.Instruction(line, V6E.vlen_bits))
    def with_policy(line):
        return (line + ", " + CFG + ", 1 /* ta, mu */").format
    widen = with_policy("renamable $v{0}m2 = PseudoVZEXT_VF2_M2 undef renamable $v{0}m2, renamable $v{1}")
    gather = with_policy("renamable $v{0}m2 = PseudoVRGATHER_VI_M2 undef renamable $v{0}m2, renamable $v{1}m2, 0")
    masked = with_policy("renamable $v{0}m2 = PseudoVADD_VV_M2_MASK renamable $v{0}m2, renamable $v8m2, "
                         "renamable $v10m2, ${1}")
    right = (add(12, 8, 10), add(8, 8, 10), narrow(8, 8), narrow(12, 8, "early-clobber "), compare(8, 8, 10),
             compare(0, 8, 10), widen(8, 9), gather(12, 8), masked(12, "v0"),
             masked(12, "v15"), exp_result(12))
    wrong = (add(12, 8, 10, tied=14), narrow(9, 8), narrow(8, 8, "early-clobber "), compare(9, 8, 10),
             widen(8, 8), gather(8, 8), masked(0, "v0"), masked(12, "v13"), masked(12, "v16"),
             select(0, 8, 10), add(9, 12, 14))
    return not any(map(bad, right)) and all(map(bad, wrong))


CASES = [v for v in list(globals().values()) if callable(v) and getattr(v, "__module__", "") == __name__
         and not v.__name__.startswith("_")]

if __name__ == "__main__":
    failed = [c.__name__ for c in CASES if not c()]
    for c in CASES:
        print("FAIL" if c.__name__ in failed else "ok  ", c.__name__)
    sys.exit(bool(failed))
