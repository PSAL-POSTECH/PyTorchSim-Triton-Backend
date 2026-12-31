"""Spike with pk, a functional device beside QEMU: the kernel object's ELF over the .raw files of its arguments, the grid
cut into program ranges across processes when no argument is read as well as written, as runtime/qemu.py does and
with its shared steps. Spike is Coprocessor's (branch vcix of riscv-isa-sim), whose ISA extension EXTENSION sends
custom-1 and custom-2 to the model; its --isa names an extension as SPIKE_SPELLING says where the machine file's name
is not its own, as the launcher before QEMU did. The caller says where Spike and pk are, how a process is spawned and
how a failure is spelled; the rest is kernel.json."""
import concurrent.futures as cf
import os
import shutil
import subprocess

from ..contract import kernel_object as ko
from ..contract import target
from .qemu import (
    NotSplittable, _prepare_worker_dir, _worker_path, describe_exit, jobs, merge_worker_outputs, name_trap,  # noqa: F401
    programs, start_records)

EXTENSION = "xcoprocessor"
SPIKE_SPELLING = {"zvfh": "zfh"}
PK_ARGV_BYTES = 2048


class SpikeError(RuntimeError):
    """A Spike process, or the launch around it, failed."""


def run_process(cmd, cwd, env, log):
    """Spawn `cmd` in `cwd` under `env`; a nonzero exit raises SpikeError naming the trap or the signal
    (describe_exit) and quoting the last 40 lines it printed."""
    log("[spike] $ " + " ".join(str(c) for c in cmd))
    proc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        said = (proc.stdout + proc.stderr).strip().splitlines()
        hint = describe_exit(proc.returncode)
        raise SpikeError(f"spike exit code {proc.returncode}" + (f" ({hint})" if hint else "")
                         + ("\n" + "\n".join(said[-40:]) if said else ""))
    return proc


def command(spike, pk, elf, manifest, runtime, raw_paths, options, scalar_values=None, worker=0, grid=None):
    """(argv, env) of Spike for the whole `grid` (default: the manifest's) under `options`: the machine's isa with
    EXTENSION, its DRAM as Spike's memory, the model, its machine config, the kernel's address range and the base
    path, then pk, the ELF, the .raw basenames (cwd=runtime), the record file of `worker`, the scalars and the grid's
    three sizes."""
    t = target.as_compiled(manifest["target"], elf)
    if t.vector_registers > 32:
        raise SpikeError(f"vpu_vector_registers={t.vector_registers}: Spike knows no instruction of more than 32")
    lo, hi = manifest["abi"]["kernel_addr"]
    isa = "_".join(dict.fromkeys([SPIKE_SPELLING.get(e, e) for e in t.isa_string().split("_")] + [EXTENSION]))
    argv = [spike, f"--isa={isa}", f"--extlib={options['model']}",
            f"-m0x{t.dram_base:x}:0x{t.dram_size:x}", f"--machine-config={options['machine_config']}",
            f"--kernel-addr={lo:x}:{hi:x}", f"--base-path={runtime}", pk, elf,
            *(os.path.basename(raw_paths[n]) for n in ko.argv_order(manifest)),
            *ko.argv_records(manifest, worker), *ko.argv_tail(manifest, scalar_values),
            *(str(g) for g in ko.refuse_grid_past_bound(manifest, manifest["grid"] if grid is None else grid))]
    return argv, dict(os.environ)


def fit_argv(cmd, elf, cwd):
    """`cmd` as is when pk's argv buffer (a pointer and the string a word, PK_ARGV_BYTES in all) holds it; else
    the words after `elf` written one a line to argv under its --base-path, and main() given "@" that file."""
    at = cmd.index(elf)
    targs = [str(c) for c in cmd[at - 1:]]
    if (len(targs) + 3) * 8 + sum(len(t.encode()) + 1 for t in targs) <= PK_ARGV_BYTES:
        return cmd
    base = next(str(c)[len("--base-path="):] for c in cmd if str(c).startswith("--base-path="))
    path = os.path.join(base, "argv")
    with open(path, "w") as fh:
        fh.write("".join(f"{t}\n" for t in targs[2:]))
    return [*cmd[:at + 1], "@" + os.path.relpath(path, cwd)]


def launch(elf, manifest, runtime, raw_paths, options, *, spike, pk, log, run=None,
           error=SpikeError, want_jobs=None, scalar_values=None, grid=None):
    """Run the whole grid, leaving each written argument in its .raw and the raw runtime-attribute records of its
    workers under runtime/runtime_attribute/ (togsim_input converts them); `run(cmd, cwd, env)` spawns one
    process (run_process by default) and `error(message)` is the exception a failed merge raises. `grid` is the launch's
    (the manifest's default); one past kernel.json's grid_bound is refused."""
    spawn = run or (lambda cmd, cwd, env: run_process(cmd, cwd, env, log))
    run = lambda cmd, cwd, env: spawn(fit_argv(cmd, elf, cwd), cwd, env)  # noqa: E731
    cmd, env = command(spike, pk, elf, manifest, runtime, raw_paths, options, scalar_values, grid=grid)
    total = programs(manifest, grid)
    n = jobs(manifest, total, log, want_jobs, name="spike")
    if n > 1:
        _split(manifest, raw_paths, cmd, env, runtime, total, n, log, run, error)
    else:
        start_records(runtime)
        run(cmd, runtime, env)
    return runtime


def _split(manifest, raw_paths, cmd, env, runtime, total, jobs, log, run, error):
    """The grid as `jobs` processes over ascending disjoint program ranges, each with its own --base-path, its
    own copy of every written .raw and its own record file; the whole grid in one process instead when two ranges
    wrote one byte differently. Each range leaves a record file of its own."""
    edges = [(total * w) // jobs for w in range(jobs + 1)]
    ranges = [(edges[w], edges[w + 1]) for w in range(jobs) if edges[w] < edges[w + 1]]
    log(f"[spike] {total} programs over {len(ranges)} processes")

    dirs, cmds = [], []
    start_records(runtime)
    for w, (lo, hi) in enumerate(ranges):
        d = os.path.join(runtime, f"part{w}")
        _prepare_worker_dir(manifest, raw_paths, d)
        dirs.append(d)
        argv = [_worker_path(manifest, raw_paths, d, runtime, c) for c in cmd]
        argv[argv.index(f"--base-path={runtime}")] = f"--base-path={d}"
        for k, c in enumerate(ko.argv_records(manifest, 0)):
            argv[argv.index(c)] = ko.argv_records(manifest, w)[k]
        cmds.append(argv + [str(lo), str(hi)])

    with cf.ThreadPoolExecutor(max_workers=len(cmds)) as pool:
        for f in cf.as_completed([pool.submit(run, c, runtime, env) for c in cmds]):
            f.result()

    try:
        merge_worker_outputs(manifest, raw_paths, dirs, error)
    except NotSplittable as why:
        log(f"[spike] {why} -- running the grid in one process instead")
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)
        start_records(runtime)
        run(cmd, runtime, env)
        return

    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)
