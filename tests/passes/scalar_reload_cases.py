"""The scalars llc spilled and the addresses it makes again, ahead of their readers (order_allocated.advance_reloads,
ScalarReloads.cpp).
    python3 tests/passes/scalar_reload_cases.py        exit 0 iff every case holds"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.contract import target  # noqa: E402
from pytorchsim_triton_compiler.pipeline.codegen.riscv import order_allocated  # noqa: E402

V6E = target.load("tpuv6e")
_RELOAD = "renamable $x{} = LD $x2, 8 :: (load (s64) from %stack.{})"
_READS = "renamable $x13 = ADD killed renamable $x{}, $x13"


def _work(n, reg=12):
    return [f"renamable $x{reg} = XOR $x{reg}, $x13" for _ in range(n)]


def _advanced(*block, kind="spill-slot", live=(12, 13)):
    """The instructions of `block`, whose registers `live` are read behind it, as the pass leaves them."""
    names = ", ".join(f"$x{r}" for r in live)
    mir = (f"name:            k\nstack:\n  - {{ id: 0, name: '', type: {kind}, offset: -8, size: 8, alignment: 8, \n"
           "      stack-id: default }\nbody:             |\n  bb.0:\n    successors: %bb.1\n    liveins: $x12, $x13\n  \n"
           + "".join(f"    {i}\n" for i in block) + f"\n  bb.1:\n    liveins: {names}\n  \n    PseudoRET "
           + ", ".join(f"implicit $x{r}" for r in live) + "\n...\n")
    out = order_allocated.advance_reloads(mir, V6E).split("  bb.0:\n")[1].split("  bb.1:\n")[0]
    return [i.strip() for i in out.split("\n") if re.match(r"    (?!liveins:|successors:)", i)]


def _between(out):
    """How many instructions stand between the reload and the one that reads it."""
    at = next(k for k, i in enumerate(out) if " = LD " in i)
    reg = re.search(r"\$x\d+", out[at])[0]
    return next(k for k in range(at + 1, len(out)) if re.search(re.escape(reg) + r"\b", out[k].split(" = ")[1])) - at - 1


def a_reload_goes_ahead_by_its_latency_and_no_further():
    """Breaks if a reload stays at its reader, which then waits for all of the load, or holds a register for longer."""
    out = _advanced(*_work(40), _RELOAD.format(10, 0), _READS.format(10))
    core = order_allocated._core(V6E)
    return _between(out) == (core["scalars"] or core["width"]) * core["scalar_load_to_use"]


def a_reload_takes_a_register_that_is_free():
    """Breaks if a reload waits for its own register while another one is free all the while."""
    own = "renamable $x13 = XOR $x10, $x13"
    out = _advanced("renamable $x11 = ADDI $x12, 1", "renamable $x13 = ADD killed $x11, $x13", *_work(20),
                    own, _RELOAD.format(10, 0), _READS.format(10))
    return _between(out) > 10 and "$x11 = LD" in "\n".join(out) and own in out


def a_register_something_reads_later_is_not_free():
    """Breaks if a reload overwrites what the next block, or an instruction behind it, still reads."""
    block = ("renamable $x11 = ADDI $x12, 1", *_work(20), "renamable $x13 = ADD $x10, $x13", _RELOAD.format(10, 0),
             _READS.format(10))
    return (_advanced(*block, live=(11, 12, 13)) == _advanced(*block, _READS.format(11))[:-1]
            and "$x10 = LD" in "\n".join(_advanced(*block, live=(11, 12, 13))))


def a_register_written_for_nothing_is_not_free():
    """Breaks if a reload's register is one that an instruction in between overwrites with what nothing reads."""
    vset = "dead renamable $x11 = PseudoVSETVLIX0 $x0, 210 /* e32, m4, ta, ma */, implicit-def $vl, implicit-def $vtype"
    out = _advanced("renamable $x11 = ADDI $x12, 1", "renamable $x13 = ADD killed $x11, $x13", *_work(8), vset,
                    *_work(4), "renamable $x13 = ADD $x10, $x13", _RELOAD.format(10, 0), _READS.format(10))
    return next(k for k, i in enumerate(out) if " = LD " in i) > next(k for k, i in enumerate(out) if "VSETVLI" in i)


def a_reload_stays_behind_what_writes_its_slot():
    """Breaks if it loads what the slot held before, from an address not made yet, or passes a tile's mark."""
    far = "$x11 = SUB $x2, $x12"
    from_far = [*_work(10), far, *_work(3), _RELOAD.format(10, 0).replace("$x2", "$x11"), _READS.format(10)]
    out = _advanced(*from_far)
    if out.index(far) != 10 or " = LD " not in out[11]:
        return False
    store = "SD $x12, $x2, 8 :: (store (s64) into %stack.0)"
    mark = 'INLINEASM &"", sideeffect mayload maystore attdialect'
    return all(out.index(i) == 10 and " = LD " in out[11] for i in (store, mark)
               for out in [_advanced(*_work(10), i, *_work(3), _RELOAD.format(10, 0), _READS.format(10))])


def an_address_goes_ahead_by_each_of_its_instructions():
    """Breaks if the instructions that make an address stay together, each waiting for the one before it."""
    chain = ["$x10 = AUIPC target-flags(riscv-pcrel-hi) @s, pre-instr-symbol <mcsymbol .Lp0>",
             "$x10 = ADDI killed $x10, target-flags(riscv-pcrel-lo) <mcsymbol .Lp0>",
             "renamable $x11 = ADDI killed $x10, 64"]
    out = _advanced(*_work(80), *chain, "renamable $x13 = ADD killed renamable $x11, $x13")
    core = order_allocated._core(V6E)
    at = [next(k for k, i in enumerate(out) if what in i) for what in ("AUIPC", "pcrel-lo", ", 64", "= ADD ")]
    return [b - a - 1 for a, b in zip(at, at[1:])] == [core["scalars"] or core["width"]] * 3


def an_address_made_early_enough_stays():
    """Breaks if an instruction no reader waits for is moved, and holds its register for longer."""
    block = ["renamable $x11 = ADDI $x12, 64", *_work(40), "renamable $x13 = ADD renamable $x11, $x13"]
    return _advanced(*_work(20), *block) == [*_work(20), *block]


def an_object_of_the_program_is_loaded_where_it_was():
    """Breaks if a load of a stack object that a pointer may write is taken for a reload."""
    block = [*_work(10), _RELOAD.format(10, 0), "renamable $x13 = ADD renamable $x10, $x13"]
    return _advanced(*block, kind="default") == block


CASES = [v for v in list(globals().values()) if callable(v) and getattr(v, "__module__", "") == __name__
         and not v.__name__.startswith("_")]

if __name__ == "__main__":
    failed = [c.__name__ for c in CASES if not c()]
    for c in CASES:
        print("FAIL" if c.__name__ in failed else "ok  ", c.__name__)
    sys.exit(bool(failed))
