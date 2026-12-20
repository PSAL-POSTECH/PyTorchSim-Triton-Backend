"""What it takes to RUN a kernel object, which the compiler does not do.

Importing this registers `qemu`, `prepare-togsim` and `verify` on the compiler's pipeline, and `togcheck` on its
--tog branch, so `--to verify` exists for the suite and for nobody else; `install_timing` adds
`timing`, for tests/pytorchsim-compile --timing. The runner underneath is a Device reading
kernel.json; the QEMU one is the package's launcher (runtime/qemu.py), which PyTorchSim calls too.
"""
from pytorchsim_triton_compiler import pipeline as compiler

from . import stages


def install():
    """Register qemu, prepare-togsim, verify and togcheck. Idempotent."""
    compiler.register_stage("qemu", stages.stage_qemu, "run on QEMU")
    compiler.register_stage("prepare-togsim", stages.stage_prepare_togsim,
                            "the runtime-attribute records qemu left, as TOGSim reads them", after="qemu")
    compiler.register_stage("verify", stages.stage_verify,
                            "compare against the torch reference")
    compiler.register_stage("togcheck", stages.stage_togcheck,
                            "record the TOG with the runtime attributes prepared, and check it (--tog)",
                            tog=True, after="prepare-togsim")
    return compiler.STAGES


def install_timing():
    """Register timing right after prepare-togsim: TOGSim runs the TOG on the runtime attributes it
    prepares, so it cannot run without them. Idempotent."""
    compiler.register_stage("timing", stages.stage_timing,
                            "gem5 tile cycles, then TOGSim on the TOG", after="prepare-togsim")
    return compiler.STAGES


install()
