"""Is the simulator this suite runs on usable, and does it speak the ISA the subtarget compiles for?

The compiler's own `doctor` does not ask: it never runs a program. Reported by
tests/pytorchsim-compile doctor, for PYTORCHSIM_COMPILE_TARGET, alongside what the compiler reports.
"""
import os
import re
import shutil

from pytorchsim_triton_compiler.driver import machine
from pytorchsim_triton_compiler.contract import kernel_object, vcix_model
from . import config


def _which(path):
    """Resolve a bare command name via PATH; absolute path or None."""
    if os.path.isabs(path):
        return path if os.path.exists(path) else None
    return shutil.which(path)


def doctor():
    """Print QEMU and what the subtarget runs on, as run_options answers them for a launch (no kernel object, so no machine yaml). True if usable."""
    r = _which(config.QEMU)
    print(f"{'QEMU':<20} {'ok' if r else 'MISSING':<8} {r or config.QEMU}")
    ok = bool(r)
    t = machine.subtarget()
    said = {"model": config.COPROCESSOR_MODEL, "machine_config": "-"}
    refused = {}
    while True:
        try:
            run = kernel_object.run_options(t, None, config.COPROCESSOR_BUILD, **said)
            break
        except vcix_model.ModelError as e:
            key = "gem5_script" if isinstance(e, vcix_model.MachineError) else "model"
            refused[key], said[key] = e, "-"
    for name, key in (("COPROCESSOR_MODEL", "model"), ("GEM5_SCRIPT", "gem5_script")):
        if key in refused:
            print(f"{name:<20} {'MISSING':<8} {refused[key]}")
            run[key] = None
    for name, path in (
            *((("COPROCESSOR_MODEL", run["model"]),) if run["model"] else ()),
            ("GEM5", config.GEM5),
            *((("GEM5_SCRIPT", run["gem5_script"]),) if run["gem5_script"] else ()),
            ("TOGSIM", config.TOGSIM),
            ("MACHINE_FILE", t.file)):
        there = bool(path) and os.path.isfile(path)
        print(f"{name:<20} {'ok' if there else 'MISSING':<8} {path or f'none for subtarget {t.name}'}")
    print(f"{'':<29} gem5 and TOGSim: only --timing needs them")
    return ok


_LLVM_VER_RE = re.compile(r"LLVM version\s+(\d+)")
