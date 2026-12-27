"""addresses_at_readers on llc's MIR before its registers are given: where registers are short, each instruction that
read an address reads that address still, made for it alone; what is no address, or stands where nothing may be put,
stays.
    python3 tests/passes/addresses_at_readers_cases.py        exit 0 iff every case holds"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.pipeline.codegen.riscv import addresses_at_readers  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import scheduler  # noqa: E402

SCALARS = 28        # llc has a register for each: 32 less x0 and the stack, the global and the thread pointer


def _global(reg, symbol):
    """The two instructions that make the address of `symbol` in `reg`."""
    return (f"{reg}9:gpr = AUIPC target-flags(riscv-pcrel-hi) {symbol}, pre-instr-symbol <mcsymbol .Lpcrel_hi0>",
            f"{reg}:gprnox0 = ADDI {reg}9, target-flags(riscv-pcrel-lo) <mcsymbol .Lpcrel_hi0>")


def _work(n):
    return [f"%{7000 + k}:gpr = XOR $x12, $x13" for k in range(n)]


def _store(reg):
    return f"SD $x12, {reg}, 0 :: (store (s64) into %ir.p)"


def _rewritten(*blocks, held=SCALARS, over=0):
    """The instructions of each of `blocks`, bb.1 and on, once the function of them is rewritten: each goes on to the
    next or to what it names, and `held` scalars are made before the first and read in each (not told) and behind the
    last, `over` more behind the last alone."""
    kept = [f"%{9000 + k}" for k in range(held + over)]
    read = [_store(r) for r in kept[:held]]
    blocks = [[f"{r}:gpr = XOR $x12, $x13" for r in kept], *([*read, *b] for b in blocks), [*map(_store, kept), "PseudoRET"]]
    body = ""
    for n, block in enumerate(blocks):
        to = sorted({n + 1, *(int(b) for i in block for b in re.findall(r"%bb\.(\d+)", i))} - {len(blocks)})
        body += (f"  bb.{n}:\n" + (f"    successors: {', '.join(f'%bb.{b}' for b in to)}\n" if to else "")
                 + "    liveins: $x10, $x11, $x12, $x13\n  \n" + "".join(f"    {i}\n" for i in block) + "\n")
    mir = "name:            k\nbody:             |\n" + body + "...\n"
    out = addresses_at_readers.rewrite(mir, machine.subtarget())
    return [[line.strip() for line in block.split("\n")
             if re.match(r"    (?!liveins:|successors:)", line) and line.strip() not in read]
            for block in re.split(r"\n?  bb\.\d+:", out)[2:-1]]


def _stored(block):
    """(the global, the byte) each store of `block` writes to, by the AUIPCs and ADDIs of the block alone."""
    high, value, out = {}, {}, []
    for i in block:
        if m := re.match(r"(%\w+):gpr\w* = AUIPC \S+hi\) (@\w+)(?: ([+-]) (\d+))?, pre-instr-symbol (\S+ \S+)$", i):
            high[m[5]] = (m[2], int((m[3] or "+") + (m[4] or "0")))
        elif m := re.match(r"(%\w+):gpr\w* = ADDI %\w+, \S+lo\) (\S+ \S+)$", i):
            value[m[1]] = high[m[2]]
        elif m := re.match(r"(%\w+):gpr\w* = ADDI (%\w+), (-?\d+)$", i):
            of = value.get(m[2]) if -2048 <= int(m[3]) < 2048 else None
            value[m[1]] = of and (of[0], of[1] + int(m[3]))
        elif m := re.match(r"SD \S+ (%\w+), 0", i):
            out.append(value.get(m[1]))
    return out


def an_address_is_made_just_before_each_of_its_readers():
    """Breaks if an address stays in the register it was first made in until its last reader."""
    [out] = _rewritten([*_global("%1", "@a"), "%2:gprnox0 = nuw ADDI %1, 64", _store("%2"), *_work(40), _store("%2")])
    issue, latency = scheduler.core_model(machine.subtarget())[0], scheduler.latency_model(machine.subtarget())
    made = [k for k, i in enumerate(out) if re.match(r"%address\d+:gprnox0 = ADDI %address\d+, 64$", i)]
    return (_stored(out) == [("@a", 64)] * 2 and not any(re.match(r"%[12]\b", i) for i in out)
            and len(out) - 1 - made[-1] == 1 + issue["issue_width"] * latency["scalar_int"][0])


def a_block_with_a_register_for_each_scalar_stays():
    """Breaks if a block llc has to spill nothing of is changed, or if one it has to is not."""
    block = [*_global("%1", "@a"), "%2:gprnox0 = nuw ADDI %1, 64", _store("%2"), *_work(40), _store("%2")]
    return _rewritten(block, held=SCALARS - 1) == [block] and _rewritten(block, held=SCALARS) != [block]


def a_scalar_that_only_lasts_over_a_block_takes_no_register_of_it():
    """Breaks if a short loop makes its addresses again each trip for the scalars that are read behind it."""
    block = [*_global("%1", "@a"), "%2:gprnox0 = nuw ADDI %1, 64", _store("%2"), *_work(40), _store("%2")]
    return _rewritten(block, held=0, over=2 * SCALARS) == [block]


def every_byte_is_reached_from_a_base():
    """Breaks if a base is further from an address than one ADDI adds, or if an address of more than two instructions
    loses one of them."""
    near = [0, 8, 2040, 2047]
    [out] = _rewritten([*_global("%1", "@a"), *(f"%{20 + k}:gprnox0 = ADDI %1, {byte}" for k, byte in enumerate(near)),
                        "%3:gpr = LUI 2", "%4:gpr = ADDIW %3, -2000", "%5:gprnox0 = ADD %1, %4",
                        "%6:gprnox0 = ADDI %5, -145", "%7:gprnox0 = ADDI %1, -2048", "%8:gprnox0 = ADDI %7, -8",
                        *(_store(f"%{20 + k}") for k in range(4)), *map(_store, ("%5", "%6", "%7", "%8"))])
    return (_stored(out) == [("@a", byte) for byte in (*near, 6192, 6047, -2048, -2056)]
            and not any(re.search(r"%[1-8]\b", i) for i in out))


def a_register_written_twice_is_no_address():
    """Breaks if what a loop steps is taken for the address it starts at."""
    loop = [_store("%5"), "%5:gprnox0 = ADDI %5, 64", "BNE %5, $x10, %bb.2"]
    before, out = _rewritten([*_global("%1", "@a"), "%5:gprnox0 = ADDI %1, 0"], loop)
    return out == loop and len(before) == 3


def an_argument_is_no_address():
    """Breaks if a register of the core, which the caller and every call write too, is taken for what the function puts
    there."""
    [out] = _rewritten(["%3:gprnox0 = COPY $x11", _store("%3"), *_global("%1", "@a"), "$x11 = ADDI %1, 64",
                        "PseudoCALL target-flags(riscv-call) &f, implicit $x11"])
    return "%3:gprnox0 = COPY $x11" in out and _store("%3") in out


def a_block_makes_its_own_base():
    """Breaks if a block reads a base another block made: it would keep its register through all that is between."""
    first, between, last = _rewritten([*_global("%1", "@a"), "%2:gprnox0 = ADDI %1, 64", _store("%2")], _work(4),
                                      [_store("%2")])
    return _stored(first) == _stored(last) == [("@a", 64)] and between == _work(4)


def a_branch_reads_what_it_did():
    """Breaks if an instruction is put between two branches."""
    branches = ["BLTU %2, $x10, %bb.2", "BGEU %2, $x10, %bb.3", "PseudoBR %bb.2"]
    out, _ = _rewritten([*_global("%1", "@a"), "%2:gprnox0 = ADDI %1, 64", *branches], _work(1))
    return out[-3:] == branches and out[-4] == "%2:gprnox0 = ADDI %1, 64"


def _made_behind(i):
    """Whether the address a store behind the instruction `i` writes to is made behind `i`, though one before it writes
    there too."""
    [out] = _rewritten([*_global("%1", "@a"), "%2:gprnox0 = ADDI %1, 64", _store("%2"), i, _store("%2")])
    return any(re.match(r"%address\d+:gprnox0 = ADDI %address\d+, 64$", line) for line in out[out.index(i):])


def an_address_is_not_held_over_a_call():
    """Breaks if an address is made before a call it has to last over: a call may write all but the saved registers."""
    return _made_behind("PseudoCALL target-flags(riscv-call) &f, implicit $x10")


def an_address_is_of_the_tile_that_reads_it():
    """Breaks if an address is made before a transfer, a wait or a tile's mark its reader stands behind: its cycles
    would be counted in another tile, or in none."""
    return _made_behind('INLINEASM &".insn r CUSTOM_3, 0, 0x40, x0, x0, x0", sideeffect mayload maystore attdialect')


CASES = [v for v in list(globals().values()) if callable(v) and getattr(v, "__module__", "") == __name__
         and not v.__name__.startswith("_")]

if __name__ == "__main__":
    failed = [c.__name__ for c in CASES if not c()]
    for c in CASES:
        print("FAIL" if c.__name__ in failed else "ok  ", c.__name__)
    sys.exit(bool(failed))
