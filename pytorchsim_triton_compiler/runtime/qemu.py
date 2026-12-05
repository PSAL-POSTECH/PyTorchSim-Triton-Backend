"""QEMU linux-user, the functional device: the kernel object's ELF over the .raw files of its arguments, the grid
cut into program ranges across processes when no argument is read as well as written. The caller says
where QEMU is, how a process is spawned and how a failure is spelled; the rest is kernel.json."""
import concurrent.futures as cf
import os
import re
import shutil
import signal
import subprocess

from ..contract import kernel_object as ko
from . import launch_common
from .launch_common import (  # noqa: F401
    LaunchError, programs, read_records, start_records, write_runtime_attributes)

TRAP_HINT = {200: "INVALID_SPAD_ACCESS"}


class QemuError(LaunchError):
    """A QEMU process, or the launch around it, failed."""


class NotSplittable(Exception):
    """Which program ran last decides the answer, so the split cannot give it."""


def describe_exit(code):
    """What an exit status means: the trap of TRAP_HINT, or the signal that killed QEMU (a negative
    status, or 128 + its number), else None."""
    if code in TRAP_HINT:
        return TRAP_HINT[code]
    number = -code if code < 0 else code - 128 if 128 < code < 160 else 0
    try:
        return signal.Signals(number).name if number else None
    except ValueError:
        return None


def run_process(cmd, cwd, env, log):
    """Spawn `cmd` in `cwd` under `env`; a nonzero exit raises QemuError naming the trap or the signal
    (describe_exit) and quoting the last 40 lines it printed."""
    log("[qemu] $ " + " ".join(str(c) for c in cmd))
    proc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        said = (proc.stdout + proc.stderr).strip().splitlines()
        hint = describe_exit(proc.returncode)
        raise QemuError(f"qemu exit code {proc.returncode}" + (f" ({hint})" if hint else "")
                        + ("\n" + "\n".join(said[-40:]) if said else ""))
    return proc


def name_trap(e):
    """`e`, a failed run's exception, with what its exit code means appended to its message."""
    m = re.search(r"exit code (-?\d+)", str(e))
    hint = describe_exit(int(m.group(1))) if m else None
    if hint:
        e.args = (f"{e.args[0]}  ({hint})",)
    return e


def command(qemu, elf, manifest, runtime, raw_paths, options, scalar_values=None, worker=0, grid=None):
    """(argv, env) of QEMU for the whole `grid` (default: the manifest's) under `options`: the .raw basenames
    (cwd=runtime), the record file of `worker`, the scalars, then the grid's three extents. The model, machine
    config and base path are the driver's PYTORCHSIM_* environment."""
    argv = [qemu, elf,
            *(os.path.basename(raw_paths[n]) for n in ko.argv_order(manifest)),
            *ko.argv_records(manifest, worker), *ko.argv_tail(manifest, scalar_values),
            *(str(g) for g in ko.refuse_grid_past_bound(manifest, manifest["grid"] if grid is None else grid))]
    env = dict(os.environ, PYTORCHSIM_EXTLIB=options["model"],
               PYTORCHSIM_MACHINE_CONFIG=options["machine_config"], PYTORCHSIM_BASE_PATH=runtime)
    return argv, env


def unbuffered(argv):
    """`argv` under stdbuf -o0 when there is one: QEMU reports a loader failure with printf, then _exit, so
    its stdout is lost to a pipe unless it is unbuffered."""
    tool = shutil.which("stdbuf")
    return [tool, "-o0", *argv] if tool else argv


def jobs(manifest, total, log, want=None):
    """How many processes walk the grid: 1 when an inout argument lets one program read another's store,
    else `want` (the caller's override), else min(8, half the cores); never more than `total`."""
    if not ko.splittable(manifest):
        inout = [a["name"] for a in manifest["args"] if a["role"] == "inout"]
        log(f"[qemu] one process: {', '.join(inout)} is read as well as "
            f"written, so a program may depend on another one's store")
        return 1
    if want:
        return max(1, min(int(want), total))
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    return max(1, min(8, cpus // 2, total))


def launch(elf, manifest, runtime, raw_paths, options, *, qemu, log, run=None,
           error=QemuError, want_jobs=None, scalar_values=None, grid=None):
    """Run the whole grid, leaving each written argument in its .raw and the runtime attributes it
    records under runtime/runtime_attribute/; `run(cmd, cwd, env)` spawns one process (run_process by
    default) and `error(message)` is the exception a failed merge or record raises. `grid` is the launch's
    (the manifest's default); one past kernel.json's grid_bound is refused."""
    spawn = run or (lambda cmd, cwd, env: run_process(cmd, cwd, env, log))
    run = lambda cmd, cwd, env: spawn(unbuffered(cmd), cwd, env)  # noqa: E731
    os.makedirs(os.path.join(runtime, "dma_access"), exist_ok=True)
    cmd, env = command(qemu, elf, manifest, runtime, raw_paths, options, scalar_values, grid=grid)
    total = programs(manifest, grid)
    n = jobs(manifest, total, log, want_jobs)
    workers = [0]
    if n > 1:
        workers = _split(manifest, raw_paths, cmd, env, runtime, total, n, log, run, error)
    else:
        start_records(runtime)
        run(cmd, runtime, env)
    record_attributes(manifest, runtime, workers, log, error)
    return runtime


def _split(manifest, raw_paths, cmd, env, runtime, total, jobs, log, run, error):
    """The grid as `jobs` processes over ascending disjoint program ranges, each with its own
    PYTORCHSIM_BASE_PATH, its own copy of every written .raw and its own record file; the whole grid in one
    process instead when two ranges wrote one byte differently. The workers whose record files hold the run."""
    edges = [(total * w) // jobs for w in range(jobs + 1)]
    ranges = [(edges[w], edges[w + 1]) for w in range(jobs) if edges[w] < edges[w + 1]]
    log(f"[qemu] {total} programs over {len(ranges)} processes")

    dirs, runs = [], []
    start_records(runtime)
    for w, (lo, hi) in enumerate(ranges):
        d = os.path.join(runtime, f"part{w}")
        _prepare_worker_dir(manifest, raw_paths, d)
        dirs.append(d)
        argv = [_worker_path(manifest, raw_paths, d, runtime, c) for c in cmd]
        for k, c in enumerate(ko.argv_records(manifest, 0)):
            argv[argv.index(c)] = ko.argv_records(manifest, w)[k]
        runs.append((argv + [str(lo), str(hi)], dict(env, PYTORCHSIM_BASE_PATH=d)))

    with cf.ThreadPoolExecutor(max_workers=len(runs)) as pool:
        for f in cf.as_completed([pool.submit(run, c, runtime, e) for c, e in runs]):
            f.result()

    try:
        merge_worker_outputs(manifest, raw_paths, dirs, error)
    except NotSplittable as why:
        log(f"[qemu] {why} -- running the grid in one process instead")
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
        start_records(runtime)
        run(cmd, runtime, env)
        return [0]

    merge_access_traces(runtime, dirs, error)
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)
    return list(range(len(ranges)))


def _worker_path(manifest, raw_paths, worker, runtime, item):
    """A written .raw's basename redirected to the worker's copy, relative to runtime; else `item`."""
    written = [os.path.basename(raw_paths[a["name"]]) for a in ko.writable(manifest)]
    if item in written:
        return os.path.join(os.path.relpath(worker, runtime), item)
    return item


def _prepare_worker_dir(manifest, raw_paths, worker):
    """A worker's own dma_access/ and its own copy of every written .raw."""
    shutil.rmtree(worker, ignore_errors=True)
    os.makedirs(os.path.join(worker, "dma_access"))
    for a in ko.writable(manifest):
        src = raw_paths[a["name"]]
        shutil.copyfile(src, os.path.join(worker, os.path.basename(src)))


def merge_worker_outputs(manifest, raw_paths, workers, error=QemuError):
    """Fold the workers' copies of each written buffer into the real one: a byte that differs from zero
    was written. Two ranges writing one byte differently raise NotSplittable, since which ran last would
    decide it; a zero stored over another range's value is not seen."""
    import numpy as np

    for a in ko.writable(manifest):
        dest = raw_paths[a["name"]]
        nbytes = ko.nbytes(a)
        base = np.zeros(nbytes, dtype=np.uint8)
        merged, written = base.copy(), np.zeros(nbytes, dtype=bool)
        for d in workers:
            got = np.fromfile(os.path.join(d, os.path.basename(dest)), dtype=np.uint8)
            if got.size != nbytes:
                raise error(f"{d} wrote {got.size} bytes for {a['name']}, expected {nbytes}")
            changed = got != base
            clash = changed & written & (got != merged)
            if clash.any():
                raise NotSplittable(
                    f"two program ranges wrote {a['name']} byte "
                    f"{int(np.flatnonzero(clash)[0])} differently, so which of "
                    f"them ran last decides the answer")
            merged[changed] = got[changed]
            written |= changed
        merged.tofile(dest)


def merge_access_traces(runtime, workers, error=QemuError):
    """Gather the workers' dma_access/ dumps: fixed names, so more than one range writing them is refused."""
    wrote = [d for d in workers if os.listdir(os.path.join(d, "dma_access"))]
    if len(wrote) > 1:
        raise error("more than one program range wrote dma_access/; it has no per-range "
                    "naming. Run the grid in one process (a job count of 1).")
    for d in wrote:
        for name in os.listdir(os.path.join(d, "dma_access")):
            os.replace(os.path.join(d, "dma_access", name),
                       os.path.join(runtime, "dma_access", name))


def record_attributes(manifest, runtime, workers, log, error=QemuError):
    """The run's record files as the files a TOG reads, or nothing for a kernel that declares no runtime
    attributes."""
    launch_common.record_attributes(manifest, runtime, workers, log, error)
