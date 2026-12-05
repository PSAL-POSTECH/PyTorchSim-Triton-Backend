"""The host, the functional device that is the machine itself: the kernel object's native executable over the
.raw files of its arguments, the whole grid in one process, leaving what QEMU leaves: each written argument in
its .raw and the runtime attributes under runtime/runtime_attribute/."""
import os
import subprocess

from ..contract import host_cpu, kernel_object as ko
from . import launch_common
from .launch_common import LaunchError, programs, start_records  # noqa: F401


class HostError(LaunchError):
    """The host process, or the launch around it, failed."""


def run_process(cmd, cwd, log):
    """Spawn `cmd` in `cwd`; a nonzero exit raises HostError quoting the last 40 lines it printed."""
    log("[host] $ " + " ".join(str(c) for c in cmd))
    proc = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        said = (proc.stdout + proc.stderr).strip().splitlines()
        raise HostError(f"host exit code {proc.returncode}" + ("\n" + "\n".join(said[-40:]) if said else ""))
    return proc


def refuse_other_cpu(manifest, error=HostError):
    """Raise `error` when this CPU lacks a feature the binary was built for (it would die on an illegal instruction)."""
    built = manifest.get(ko.HOST_CPU)
    if built is None:
        return
    lacks = host_cpu.missing(built["features"], host_cpu.read()["features"])
    if lacks:
        raise error(f"this host binary was built for a {built['model']} and needs {', '.join(lacks)}, which this CPU "
                    f"({host_cpu.read()['model']}) lacks; compile the kernel again on this machine")


def command(binary, manifest, raw_paths, scalar_values=None, grid=None):
    """The executable's argv for the whole `grid` (the manifest's default): the .raw paths, the record file when
    the kernel records runtime attributes, the scalars, the grid's three extents."""
    return [binary, *(raw_paths[n] for n in ko.argv_order(manifest)), *ko.argv_records(manifest, 0),
            *ko.argv_tail(manifest, scalar_values),
            *(str(g) for g in ko.refuse_grid_past_bound(manifest, manifest["grid"] if grid is None else grid))]


def launch(binary, manifest, runtime, raw_paths, options=None, *, log, run=None, error=HostError, want_jobs=None,
           scalar_values=None, grid=None, **_):
    """Run the whole grid in one process, leaving each written argument in its .raw and the runtime attributes
    it records under runtime/runtime_attribute/; `run(cmd, cwd)` spawns it (run_process by default) and
    `error(message)` is the exception a failed record raises. `options`, `want_jobs` and the QEMU paths a
    caller passes are not read. `grid` is the launch's (the manifest's default)."""
    refuse_other_cpu(manifest, error)
    spawn = run or (lambda cmd, cwd: run_process(cmd, cwd, log))
    os.makedirs(os.path.join(runtime, "dma_access"), exist_ok=True)
    start_records(runtime)
    spawn(command(binary, manifest, raw_paths, scalar_values, grid), runtime)
    launch_common.record_attributes(manifest, runtime, [0], log, error, tag="host")
    return runtime
