"""The micro-ops the compiler counts a vector instruction as when it orders machine code
(dialect/src/lib/AllocatedMir.cpp) are those gem5 makes of it: a program with a sample of each is run there.
    python3 tests/runtime/micro_op_cases.py        exit 0 iff every case holds"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from pytorchsim_triton_compiler.contract import cp_model, gem5_samples, machine  # noqa: E402
from pytorchsim_triton_compiler.dialect.pytorchsim import native  # noqa: E402
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

#: An operation of each kind, as llc names it and as an assembler reads it, at 32 bits an element.
OPERATIONS = {
    "PseudoVADD_VV_{}": "vadd.vv v8, v16, v24", "PseudoVADD_VV_{}_MASK": "vadd.vv v8, v16, v24, v0.t",
    "PseudoVFMACC_VV_{}_E32": "vfmacc.vv v8, v16, v24", "PseudoVFDIV_VV_{}_E32": "vfdiv.vv v8, v16, v24",
    "PseudoVID_V_{}": "vid.v v8", "PseudoVMV_V_I_{}": "vmv.v.i v8, 1",
    "PseudoVMERGE_VVM_{}": "vmerge.vvm v8, v16, v24, v0", "PseudoVMSEQ_VV_{}": "vmseq.vv v0, v16, v24",
    "PseudoVMFLT_VV_{}": "vmflt.vv v0, v16, v24", "PseudoVMFLT_VV_{}_MASK": "vmflt.vv v8, v16, v24, v0.t",
    "PseudoVNSRL_WI_{}": "vnsrl.wi v8, v16, 0", "PseudoVFNCVT_F_F_W_{}_E32": "vfncvt.f.f.w v8, v16",
    "PseudoVZEXT_VF2_{}": "vzext.vf2 v8, v16", "PseudoVSLIDEUP_VI_{}": "vslideup.vi v8, v16, 1",
    "PseudoVRGATHER_VI_{}": "vrgather.vi v8, v16, 0", "PseudoVRGATHER_VV_{}_E32": "vrgather.vv v8, v16, v24",
    "PseudoVREDSUM_VS_{}_E32": "vredsum.vs v8, v16, v24", "PseudoVFREDMAX_VS_{}_E32": "vfredmax.vs v8, v16, v24",
    "PseudoVLE32_V_{}": "vle32.v v8, (a2)", "PseudoVSE32_V_{}_MASK": "vse32.v v8, (a2), v0.t",
    "PseudoVLSE32_V_{}": "vlse32.v v8, (a2), a3", "PseudoVSSE32_V_{}": "vsse32.v v8, (a2), a3"}
#: These write a group twice as wide: gem5 takes no widest one.
WIDENING = {"PseudoVWADD_VV_{}": "vwadd.vv v8, v16, v24", "PseudoVFWCVT_F_F_V_{}_E32": "vfwcvt.f.f.v v8, v16",
            "PseudoVFWMACC_VV_{}_E32": "vfwmacc.vv v8, v16, v24"}
#: These name no group, or say its registers in their name.
OTHERS = {"PseudoVMAND_MM_B8": "vmand.mm v0, v8, v9", "PseudoVMV_S_X": "vmv.s.x v8, x0",
          "PseudoVMV_X_S": "vmv.x.s x5, v8", "VL2RE32_V": "vl2re32.v v8, (a2)", "VS4R_V": "vs4r.v v8, (a2)",
          "VMV8R_V": "vmv8r.v v8, v16"}
GROUPS = ("MF2", "M1", "M2", "M4", "M8")
MANY = 20


def _program(texts):
    """The assembly text of a program whose sample k runs MANY times the instruction `texts[k]` (group, text)."""
    lines = [".globl _start", "_start:", "la a2, data", "li a3, 4"]
    for k, (group, text) in enumerate(texts):
        lines += [f"vsetvli a4, x0, e32, {group.lower()}, ta, ma", f"li a0, {k}", "li a1, 0", gem5_samples.SAMPLE_OPEN,
                  *[text] * MANY, "li a0, 0", gem5_samples.SAMPLE_CLOSE]
    return "\n".join([*lines, "li a7, 93", "ecall", ".data", ".balign 64", f"data: .zero {4 * 32 * 64}"])


def _counted(texts):
    """How many micro-ops gem5 makes of each instruction `texts` states: a sample's, less those of an empty one."""
    t = machine.subtarget()
    with tempfile.TemporaryDirectory() as d:
        ll, obj, elf, out = (os.path.join(d, f) for f in ("samples.ll", "samples.o", "samples", "m5out"))
        with open(ll, "w") as f:
            f.writelines(f'module asm "{line}"\n' for line in _program([("M1", ""), *texts]).splitlines())
        for step in ([toolchain.LLC, f"-march={t.llc_march()}", f"-mattr={t.llc_mattr()}", "-filetype=obj", ll,
                      "-o", obj],
                     [toolchain.RISCV_GCC, "-nostdlib", "-static", f"-march={t.gcc_march()}", f"-mabi={t.gcc_mabi()}",
                      obj, "-o", elf],
                     [toolchain.GEM5, "-r", "--stdout-file=sto.log", "-d", out, cp_model.gem5_script(t.accel),
                      "-c", elf, "--model", cp_model.find(toolchain.COPROCESSOR_BUILD, t.accel),
                      "--machine-config", t.write_model_yaml(os.path.join(d, "machine.yml"))]):
            subprocess.run(step, check=True, capture_output=True)
        with open(os.path.join(out, gem5_samples.CONFIG)) as f:
            config = json.load(f)
        with open(os.path.join(out, gem5_samples.STATS)) as f:
            dumps = gem5_samples.samples(f.read(), gem5_samples.issue_width(config),
                                         gem5_samples.model_counters(config))
    ops = [dumps[k, 0]["units"][gem5_samples.ISSUE]["admitted"] for k in range(len(texts) + 1)]
    return [(n - ops[0]) / MANY for n in ops[1:]]


def micro_ops_are_gem5s():
    said = [(name.format(g), g, text) for g in GROUPS for name, text in OPERATIONS.items()]
    said += [(name.format(g), g, text) for g in GROUPS[:-1] for name, text in WIDENING.items()]
    said += [(name, "M1", text) for name, text in OTHERS.items()]
    counted = _counted([(g, text) for _, g, text in said])
    wrong = [f"{name}: {here} here, {there:g} in gem5" for (name, _, _), there in zip(said, counted)
             if (here := native().micro_ops(name, machine.subtarget().vlen_bits)) != there]
    return not wrong, wrong


CASES = [micro_ops_are_gem5s]


if __name__ == "__main__":
    failed = 0
    for case in CASES:
        ok, said = case()
        failed += not ok
        print(("ok   " if ok else "FAIL ") + case.__name__, *said, sep="\n     ")
    sys.exit(bool(failed))
