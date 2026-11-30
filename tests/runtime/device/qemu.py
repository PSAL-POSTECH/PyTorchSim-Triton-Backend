"""QEMU -- the functional device: the package's launcher (runtime/qemu.py) run as a stage, with
this suite's QEMU, job count, process spawner and failure spelling."""
import os

from pytorchsim_triton_compiler.contract import kernel_object
from pytorchsim_triton_compiler.runtime import qemu
from . import as_compiled, config
from .base import Device


class QemuDevice(Device):
    """Runs the whole launch grid, splitting it across processes when it can."""

    name = "qemu"

    def launch(self, req):
        return _launch(req)


def _launch(req):
    """QEMU over req's tensors under the options the object was compiled for; a failed run's message
    names the trap or the signal its exit code means. PYTORCHSIM_COMPILE_QEMU_JOBS overrides the job count."""
    elf = req.artifact("elf")
    run = as_compiled.run_options(req, kernel_object.QEMU_OPTIONS)
    try:
        with req.step("run the grid"):
            qemu.launch(elf, req.manifest, req.runtime_dir, req.raw_paths, run,
                        qemu=config.QEMU, log=req.log,
                        run=lambda cmd, cwd, env: req.run("qemu", cmd, cwd=cwd, env=env), error=req.error,
                        grid=req.grid, want_jobs=os.environ.get("PYTORCHSIM_COMPILE_QEMU_JOBS", "").strip())
    except Exception as e:
        qemu.name_trap(e)
        raise
    req.log("[qemu] qemu finished")
    return req.runtime_dir
