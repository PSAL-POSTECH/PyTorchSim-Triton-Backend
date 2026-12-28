"""order_allocated on llc's allocated MIR: what the machine verifier accepts and is wrong all the same. A register of the
caller's is only the function's to use where it is saved; a value made again is all of the value, from bytes that hold it.
    python3 tests/passes/order_allocated_cases.py        exit 0 iff every case holds"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.pipeline.codegen.riscv import order_allocated  # noqa: E402

SPILL = "@k.vspill"


def _ordered(body):
    return order_allocated.order("name:            k\nbody:             |\n" + body + "\n...\n", machine.subtarget())


def _block(n, text, *lines):
    return f"  bb.{n}:\n" + "".join(f"    {t}\n" for t in text) + "  \n" + "".join(f"    {t}\n" for t in lines)


def _defined(text):
    return set(re.findall(r"\$(x\d+) = ", text))


def a_saved_register_is_the_callers_where_the_save_is_not():
    """llc saves x8 on the one path that needs it (shrink-wrapping): behind the restore it is the caller's again."""
    work = [t for k in range(12) for t in (f"renamable $x12 = LD renamable $x10, {8 * k} :: (load (s64) from %ir.p{k})",
                                           "renamable $x11 = ADD killed renamable $x11, killed renamable $x12")]
    out = _ordered(
        _block(0, ["successors: %bb.1, %bb.2", "liveins: $x10, $x11, $x1, $x8"], "BNE renamable $x11, $x0, %bb.2")
        + _block(1, ["successors: %bb.2", "liveins: $x10, $x11, $x1, $x8"],
                 "$x2 = frame-setup ADDI $x2, -16", "frame-setup SD killed $x8, $x2, 8 :: (store (s64) into %stack.0)",
                 "renamable $x8 = ADDI $x11, 1", "renamable $x11 = ADD renamable $x8, $x11",
                 "$x8 = frame-destroy LD $x2, 8 :: (load (s64) from %stack.0)", "$x2 = frame-destroy ADDI $x2, 16")
        + _block(2, ["liveins: $x10, $x11, $x1, $x8"], *work, "PseudoRET implicit $x11"))
    return "x8" not in _defined(out[out.index("bb.2:\n"):])


def a_frame_pointer_is_no_free_register():
    work = [t for k in range(12) for t in (f"renamable $x12 = LD renamable $x10, {8 * k} :: (load (s64) from %ir.p{k})",
                                           "renamable $x11 = ADD killed renamable $x11, killed renamable $x12")]
    out = _ordered(
        _block(0, ["successors: %bb.1", "liveins: $x10, $x11, $x1, $x8"], "$x2 = frame-setup ADDI $x2, -16",
               "frame-setup SD killed $x8, $x2, 8 :: (store (s64) into %stack.0)", "$x8 = frame-setup ADDI $x2, 16",
               *work)
        + _block(1, ["liveins: $x11"], "$x2 = frame-destroy ADDI $x8, -16",
                 "$x8 = frame-destroy LD $x2, 8 :: (load (s64) from %stack.0)", "$x2 = frame-destroy ADDI $x2, 16",
                 "PseudoRET implicit $x11"))
    return "renamable $x8 = " not in out


def the_halves_of_a_slot_are_two_values():
    out = _ordered(_block(0, ["liveins: $x10, $x11"], "SD $x10, $x2, 0 :: (store (s64) into %stack.0)",
                          "SD $x11, $x2, 8 :: (store (s64) into %stack.0 + 8)", 'INLINEASM &"", 1 /* sideeffect */',
                          "$x13 = LD $x2, 0 :: (load (s64) from %stack.0)",
                          "$x14 = LD $x2, 8 :: (load (s64) from %stack.0 + 8)",
                          "PseudoRET implicit $x13, implicit $x14"))
    return "SD $x10" in out and "SD $x11" in out


def a_group_is_read_from_no_buffer_that_holds_half_of_it():
    def address(at, n):
        return (f"$x12 = AUIPC target-flags(riscv-pcrel-hi) {SPILL} + {at}, pre-instr-symbol <mcsymbol .L{n}>",
                f"$x12 = ADDI $x12, target-flags(riscv-pcrel-lo) <mcsymbol .L{n}>")
    half = "VS1R_V $v8, $x10, implicit $v8m2 :: (store (<vscale x 1 x s64>) into @b, addrspace 1)"
    out = _ordered(_block(0, ["liveins: $x10, $v8m2"], half, *address(64, 1),
                          f"VS2R_V $v8m2, $x12 :: (store (<vscale x 2 x s64>) into {SPILL} + 64, addrspace 1)",
                          'INLINEASM &"", 1 /* sideeffect */', half, *address(64, 2),
                          f"$v14m2 = VL2RE8_V $x12 :: (load (<vscale x 2 x s64>) from {SPILL} + 64, addrspace 1)",
                          "PseudoRET implicit $v14m2"))
    return "from @b" not in out


def a_length_in_x20_is_not_the_longest_one():
    """The stack pointer, x2, stands for the longest: it is above any length. Runs of over 64 have vsetvlis anew."""
    end = "implicit $vl, implicit $vtype"
    work = [t for k in range(22) for t in (
        f"renamable $v8 = PseudoVLE32_V_M1 undef renamable $v8, $x10, $noreg, 5, 2, {end} :: "
        f"(load (s512) from @a + {64 * k}, addrspace 1)",
        "renamable $v9 = nofpexcept PseudoVFADD_VV_M1_E32 undef renamable $v9, killed renamable $v8, renamable $v8, "
        f"7, $noreg, 5, 1, {end}, implicit $frm",
        f"PseudoVSE32_V_M1 killed renamable $v9, $x11, $noreg, 5, {end} :: "
        f"(store (s512) into @b + {64 * k}, addrspace 1)")]
    out = _ordered(_block(0, ["liveins: $x10, $x11, $x20"], "dead $x0 = PseudoVSETVLI renamable $x20, 208, "
                          "implicit-def $vl, implicit-def $vtype", *work, "PseudoRET"))
    return "PseudoVSETVLI renamable $x20, " in out


def a_pop_stays_behind_what_gives_another_unit_work():
    """A pop holds the core up till its unit has the result: an earlier place starts the other unit that much later."""
    end = "implicit $vl, implicit $vtype"
    unit = "-1 /* vl=VLMAX */, 5 /* e32 */, implicit-def dead $sf_vcix_state, implicit $sf_vcix_state, " + end
    out = _ordered(_block(
        0, ["liveins: $x10, $x11"], "dead $x0 = PseudoVSETVLI $x0, 210, implicit-def $vl, implicit-def $vtype",
        f"renamable $v4m4 = PseudoVL4RE32_V $x10 :: (load (<vscale x 1 x s2048>) from @a, addrspace 1)",
        f"PseudoSF_VC_IV_SE_M4 1, 1, killed renamable $v4m4, 11, {unit}",
        f"renamable $v8 = PseudoSF_VC_V_I_SE_M1 2, 0, 0, {unit}",
        "VS1R_V killed renamable $v8, $x11 :: (store (<vscale x 1 x s64>) into @b, addrspace 1)", "PseudoRET"))
    return out.index("PseudoSF_VC_IV_SE_M4 1, 1") < out.index("PseudoSF_VC_V_I_SE_M1 2, 0")


CASES = [v for v in list(globals().values()) if callable(v) and getattr(v, "__module__", "") == __name__
         and not v.__name__.startswith("_")]

if __name__ == "__main__":
    failed = [c.__name__ for c in CASES if not c()]
    for c in CASES:
        print("FAIL" if c.__name__ in failed else "ok  ", c.__name__)
    sys.exit(bool(failed))
