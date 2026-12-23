"""Spike -- a functional device beside QEMU: the package's launcher (runtime/spike.py) run as a stage, with this
suite's Spike, pk, job count, process spawner and failure spelling. A case names it with device="spike"; QEMU stays
every other case's."""
import os

from pytorchsim_triton_compiler.contract import kernel_object
from pytorchsim_triton_compiler.runtime import spike
from . import as_compiled, config
from .base import Device


class SpikeDevice(Device):
    """Runs the whole launch grid under Spike and pk, splitting it across processes when it can."""

    name = "spike"

    def launch(self, req):
        return _launch(req)


def _launch(req):
    """Spike over req's tensors under the options the object was compiled for; a failed run's message
    names the trap or the signal its exit code means. PYTORCHSIM_COMPILE_QEMU_JOBS overrides the job count."""
    elf = req.artifact("elf")
    run = as_compiled.run_options(req, kernel_object.QEMU_OPTIONS)
    try:
        with req.step("run the grid"):
            spike.launch(elf, req.manifest, req.runtime_dir, req.raw_paths, run,
                         spike=config.SPIKE, pk=config.PK, log=req.log,
                         run=lambda cmd, cwd, env: req.run("spike", cmd, cwd=cwd, env=env), error=req.error,
                         grid=req.grid, want_jobs=os.environ.get("PYTORCHSIM_COMPILE_QEMU_JOBS", "").strip())
    except Exception as e:
        spike.name_trap(e)
        raise
    req.log("[spike] spike finished")
    return req.runtime_dir
