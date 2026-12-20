"""The host -- the functional device that is the machine itself: the package's launcher (runtime/host.py) run as a
stage, over the native executable the host codegen built."""
from pytorchsim_triton_compiler.runtime import host
from .base import Device


class HostDevice(Device):
    """Runs the whole launch grid in one process."""

    name = "host"

    def launch(self, req):
        binary = req.artifact("host_binary")
        with req.step("run the grid"):
            host.launch(binary, req.manifest, req.runtime_dir, req.raw_paths, log=req.log,
                        run=lambda cmd, cwd: req.run("host", cmd, cwd=cwd), error=req.error, grid=req.grid)
        req.log("[host] host finished")
        return req.runtime_dir
