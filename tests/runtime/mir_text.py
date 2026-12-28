"""Texts of llc's machine IR behind its vectors' registers, for cases of a few instructions: the vector instructions,
each by the registers it writes and reads, and a function of some blocks of them."""

CFG = "-1 /* vl=VLMAX */, 5 /* e32 */"
HALF = "-1 /* vl=VLMAX */, 4 /* e16 */"
STATE = "implicit-def dead $sf_vcix_state, implicit $sf_vcix_state"
WAIT = 'INLINEASM &".insn r CUSTOM_3, 0, 0x41, x0, x0, x0", sideeffect mayload maystore attdialect'
CALL = "PseudoCALL target-flags(riscv-call) @f, csr_ilp32d_lp64d, implicit-def dead $x1, implicit $x10"
SLOT = "  - {{ id: {}, name: '', type: spill-slot, offset: 0, size: {}, alignment: 8, stack-id: scalable-vector }}\n"
MODULE = """--- |
  @a = external addrspace(1) global i8
  @b = external addrspace(1) global i8
  declare void @f()
  define void @k() {
    ret void
  }
...
---
"""


def group(first, registers=2):
    return f"$v{first}" + (f"m{registers}" if registers > 1 else "")


def _whole(first, registers):
    """(`registers` from v`first` on as an operand, their type in memory)."""
    return f"renamable {group(first, registers)}", f"(<vscale x 1 x s{64 * registers}>)"


def load(to, at=0, registers=2):
    whole, held = _whole(to, registers)
    return f"{whole} = VL{registers}RE32_V %1 :: (load {held} from @a + {at}, addrspace 1)"


def store(of, at=0, into="@b", address="%2", registers=2):
    whole, held = _whole(of, registers)
    return f"VS{registers}R_V {whole}, {address} :: (store {held} into {into} + {at}, addrspace 1)"


def work(op, to, a, b, registers=2, cfg=CFG, tied=None):
    """`op` of two vectors, whose result is by definition in the register of the operand `tied`, its own."""
    return (f"renamable {group(to, registers)} = PseudoV{op}_VV_M{registers} "
            f"undef renamable {group(to if tied is None else tied, registers)}, renamable {group(a, registers)}, "
            f"renamable {group(b, registers)}, {cfg}, 1 /* ta, mu */")


def multiply_add(to, a, b):
    """A sum and a product, in the registers of the sum."""
    return (f"renamable $v{to}m2 = PseudoVMACC_VV_M2 renamable $v{to}m2, renamable $v{a}m2, renamable $v{b}m2, {CFG}, "
            f"1 /* ta, mu */")


def add(to, a, b, cfg=CFG, tied=None):
    return work("ADD", to, a, b, cfg=cfg, tied=tied)


def splat(to, registers=2, cfg=CFG):
    """A vector made of nothing the core has to wait for."""
    return (f"renamable {group(to, registers)} = PseudoVMV_V_I_M{registers} "
            f"undef renamable {group(to, registers)}, 1, {cfg}, 0 /* tu, mu */")


def compare(to, a, b):
    return f"renamable $v{to} = PseudoVMSLT_VV_M2 renamable $v{a}m2, renamable $v{b}m2, {CFG}"


def select(to, a, b):
    return (f"renamable $v{to}m2 = PseudoVMERGE_VVM_M2 undef renamable $v{to}m2, renamable $v{a}m2, renamable $v{b}m2, "
            f"$v0, {CFG}")


def narrow(to, a, flags=""):
    return (f"{flags}renamable $v{to} = PseudoVNSRL_WI_M1 undef renamable $v{to}, renamable $v{a}m2, 0, {CFG}, "
            f"3 /* ta, ma */")


def exp(of, registers=2):
    x = f"renamable {group(of, registers)}"
    return f"PseudoSF_VC_VV_SE_M{registers} 3, 0, {x}, {x}, {CFG}, {STATE}"


def exp_result(to, registers=2):
    return f"renamable {group(to, registers)} = PseudoSF_VC_V_X_SE_M{registers} 3, 0, $x0, {CFG}, {STATE}"


def tanh(to, of):
    """The exponent unit's function that gives its result to a register itself."""
    return f"renamable $v{to}m2 = PseudoSF_VC_V_IV_SE_M2 1, renamable $v{of}m2, 0, {CFG}, {STATE}"


def exchange(of):
    """A push of the first exchange unit, which hands each value to another lane."""
    return f"PseudoSF_VC_IV_SE_M2 3, 0, renamable $v{of}m2, 4, {CFG}, {STATE}"


def exchanged(to):
    return f"renamable $v{to}m2 = PseudoSF_VC_V_I_SE_M2 1, 0, 0, {CFG}, {STATE}"


def _matrix(opcode, of, field, array=0, cfg=CFG):
    return f"PseudoSF_VC_IV_SE_M2 {opcode}, {array}, renamable $v{of}m2, {field}, {cfg}, {STATE}"


def prep(of, array=0, inputs=False):
    """A vmatprep of bf16."""
    return _matrix(2, of, 7 if inputs else 3, array)


def weights(of, array=0):
    """A vmatpush of bf16 into the first half of the depth."""
    return _matrix(1, of, 11, array)


def matmul(of, array=0, cfg=CFG):
    """A vmatmul of bf16 with the weights pushed last."""
    return _matrix(0, of, 7, array, cfg)


def product(to, array=0):
    """A vpop of the lower columns."""
    return f"renamable $v{to}m2 = PseudoSF_VC_V_I_SE_M2 2, {array}, 0, {CFG}, {STATE}"


def lane_index(to):
    """The lanes' numbers, which the Misc unit makes of nothing it holds."""
    return f"renamable $v{to}m2 = PseudoSF_VC_V_I_M2 0, 0, 0, {CFG}"


def spill(of, slot, registers=2):
    whole, held = _whole(of, registers)
    return f"VS{registers}R_V {whole}, %stack.{slot} :: (store {held} into %stack.{slot}, align 8)"


def reload(to, slot, registers=2):
    whole, held = _whole(to, registers)
    return f"{whole} = VL{registers}RE8_V %stack.{slot} :: (load {held} from %stack.{slot}, align 8)"


def text(*blocks, slots=()):
    """A function of `blocks`, each its instructions, the blocks behind it and the vector registers it is entered with,
    its frame with spill slots of `slots` registers."""
    frame = "\n" + "".join(SLOT.format(n, 8 * registers) for n, registers in enumerate(slots)) if slots else " []\n"
    body = ""
    for n, (lines, to, *entered) in enumerate(blocks):
        held = ", ".join([*([] if n else ["$x10", "$x11"]), *entered])
        body += (f"  bb.{n}:\n" + (f"    successors: {', '.join(f'%bb.{b}' for b in to)}\n" if to else "")
                 + (f"    liveins: {held}\n" if held else "") + "  \n" + "".join(f"    {i}\n" for i in lines) + "\n")
    return (f"{MODULE}name:            k\ntracksRegLiveness: true\nstack:{frame}body:             |\n{body}\n...\n")
