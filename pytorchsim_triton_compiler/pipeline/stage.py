"""What every stage shares: the context it runs in, and how it runs a tool. Its own module so the stage modules
and the suite's stages can import it without importing pipeline, which imports them."""
import os
import shutil
import subprocess
import time

from ..contract import machine
from ..contract.stage_error import StageError
from . import timer


DUMP_PASSES_ENV = "PYTORCHSIM_COMPILE_DUMP_PASSES"
"""Set (not "" or "0"), the target-independent, target-specific and codegen steps write each pass's IR to passes/<layer>/; unset,
they do not -- printing a whole module after every pass is much of a large kernel's compile. A spec
whose expect_ir names a file there turns it on for its own run (compiler._run_stages)."""


def dump_passes_asked():
    return os.environ.get(DUMP_PASSES_ENV, "") not in ("", "0")


def dumps_passes(ctx):
    """Whether this run writes every pass's IR: the ctx's say, or the environment's for a ctx made without one."""
    return getattr(ctx, "dump_passes", dump_passes_asked())


class Stage:
    """What every stage of the pipeline is: its passes, in the order they run (each a module with NAME and
    run(module, **opts)), and what it does after them. A codegen's stage also states its DIALECTS (the dialects its
    lowered module may hold) and its LAUNCHER (the module, under this package's root, whose launch() runs the kernel
    object)."""

    PASSES = ()

    def prepare(self, ctx):
        """What both processes need when the tog stage is forked beside this one: made once, before the fork."""

    def run(self, ctx):
        """"""

    def dot_rows(self, elem):
        """How many rows of a dot's result, whose inputs hold `elem`, one pop of the matrix unit writes: a tile a dot
        makes is cut to whole ones, and a loop reading it is walked in one width; None: no matrix unit."""
        return None


def concrete_stage(module):
    """The one Stage subclass `module` defines (Triton's _find_concrete_subclasses)."""
    import inspect

    from ..contract.target import PassGateError
    found = [c for c in vars(module).values()
             if inspect.isclass(c) and issubclass(c, Stage) and c.__module__ == module.__name__]
    if len(found) != 1:
        raise PassGateError(f"{module.__name__} defines {len(found)} Stage subclasses, not one: {found}")
    return found[0]


def pass_dir_for(ctx, name):
    """The workdir's `name` dump directory, emptied when this run writes it (ctx.dump_passes) and gone
    when it does not: either way no dump of an earlier run is left to read as this one's."""
    path = ctx.path(name)
    if dumps_passes(ctx):
        return fresh_dir(path)
    shutil.rmtree(path, ignore_errors=True)
    return path


def fresh_dir(path):
    """`path` as an empty directory: a pass dump left from an earlier run would read as this one's."""
    os.makedirs(path, exist_ok=True)
    for stale in os.listdir(path):
        os.remove(os.path.join(path, stale))
    return path


def lapper():
    """lap(name): the seconds since the last lap (or since this was made) charged to pass `name`."""
    mark = [time.perf_counter()]

    def lap(name):
        timer.PROF.add_pass(name, time.perf_counter() - mark[0])
        mark[0] = time.perf_counter()
    return lap


def run_passes(module, passes, opts, *, stage, artifact=None, dump_dir=None, dump=False,
               checks=(), lap=None):
    """`passes` in order over `module`, in place, each as pass.run(module, **opts); the one loop of every stage.
    A pass with MARKERS none of which is an op of the module is skipped; one with CHECK has no dump and no number.
    After each pass what it FORBIDS and each of `checks`, callables
    (name, module, dumped file) raising a StageError, are held to the module; with `dump` its IR goes to
    dump_dir/NN-<name>.mlir (written for a refusal to name either way). An exception a pass raises is a
    StageError of `stage` over `artifact`. Returns {pass: what it returned}."""
    from mlir.ir import Location

    from ..support.passes import dump_name, forbidden, forbids, pass_name
    from ..support.ir_utils import ops_held

    lap = lap or lapper()
    marked = any(hasattr(p, "MARKERS") for p in passes)
    held = ops_held(module) if marked else None
    returned, at = {}, 0
    for p in passes:
        check = getattr(p, "CHECK", False)
        if check and not opts.get("checked", True):
            continue
        at += 0 if check else 1
        if hasattr(p, "MARKERS") and held.isdisjoint(p.MARKERS):
            continue
        nm = pass_name(p)
        try:
            with module.context, Location.unknown():
                returned[p] = p.run(module, **opts)
        except StageError as e:
            e.artifact = e.artifact or artifact
            raise
        except Exception as e:  # noqa: BLE001
            raise StageError(stage, str(e), artifact=artifact, stderr=repr(e)) from e
        path = None
        if dump_dir and not check:
            path = os.path.join(dump_dir, f"{at:02d}-{dump_name(p)}.mlir")
        written = False
        if dump and path:
            _write_dump(path, module)
            written = True
        left = forbidden(p, module)
        try:
            if left:
                patterns, source = forbids(p)
                raise StageError(
                    stage, f"{nm} left {sum(c for _, c, _ in left)} op(s) it declared would not survive it: "
                    f"{', '.join(f'{n} x{c}' for n, c, _ in left)}. First at {left[0][2]}. "
                    f"{os.path.basename(source or '?')} declares FORBIDS = {patterns!r}, and every pass below "
                    f"{nm} is written as though these do not exist -- so whatever fails next would name something "
                    f"else. The IR it produced is {path}.", artifact=path)
            for c in checks:
                c(nm, module, path)
        except StageError:
            if path and not written:
                _write_dump(path, module)
            raise
        lap(nm)
        if marked:
            held = ops_held(module)
    return returned


def _write_dump(path, module):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(str(module))


class Ctx:
    """One compile: the kernel, its workdir and log."""

    def __init__(self, spec, kernel_path, workdir, verbose=False, forks=False):
        self.spec = spec
        self.kernel_path = os.path.abspath(kernel_path)
        self.workdir = os.path.abspath(workdir)
        self.verbose = verbose
        self.forks = forks      # whether parts of it may run in parallel (parallel_stage.py)
        self.dump_passes = dump_passes_asked()  # each pass's IR to passes/<layer>/
        self.grid_bound = tuple(getattr(spec, "grid", ()))  # the size per axis the compile assumes
        self.llvm_ir = None     # the LLVM IR file translated from the module in memory (codegen.write_llvm_ir)
        self.module = None  # the module the stage's passes ran over, while its run executes
        os.makedirs(self.workdir, exist_ok=True)
        self.log_path = os.path.join(self.workdir, "stage.log")

    @property
    def subtarget(self):
        """The machine, as the programs of the launch the compile assumes (grid_bound) find it."""
        t = machine.subtarget()
        return t.for_one_program() if self.grid_bound == (1, 1, 1) else t

    def path(self, name):
        return os.path.join(self.workdir, name)

    def log(self, msg):
        with open(self.log_path, "a") as f:
            f.write(msg.rstrip() + "\n")
        if self.verbose:
            print(msg.rstrip())

    def warn(self, msg):
        """Log AND always print -- for things that predict a later failure."""
        with open(self.log_path, "a") as f:
            f.write(msg.rstrip() + "\n")
        print(f"          ! {msg.rstrip()}")


def run_tool(ctx, stage, cmd, **kw):
    """Run `cmd`, log what it printed, and raise a StageError naming `stage` if it failed."""
    return finish_tool(ctx, stage, start_tool(ctx, cmd, **kw))


class Running:
    """A tool start_tool() left running; wait() reads what it printed once and returns it."""

    def __init__(self, ctx, cmd, **kw):
        self.cmd, self.printable = cmd, " ".join(str(c) for c in cmd)
        ctx.log(f"$ {self.printable}")
        self._t0, self._done = time.perf_counter(), None
        self._proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, **kw)

    def wait(self):
        if self._done is None:
            try:
                out, err = self._proc.communicate()
            finally:
                timer.PROF.add_tool(self.cmd[0], time.perf_counter() - self._t0)
            self._done = subprocess.CompletedProcess(self.cmd, self._proc.returncode, out, err)
        return self._done


def start_tool(ctx, cmd, **kw):
    """`cmd` started and left running, for finish_tool."""
    return Running(ctx, cmd, **kw)


def finish_tool(ctx, stage, running):
    """Wait for a start_tool() command, log what it printed, and raise a StageError naming `stage` if it
    failed; a CompletedProcess."""
    proc, printable = running.wait(), running.printable
    if proc.stdout:
        ctx.log(proc.stdout)
    if proc.stderr:
        ctx.log(proc.stderr)
    if proc.returncode != 0:
        said = _last_line(proc.stderr) or _last_line(proc.stdout)
        raise StageError(stage,
                         f"command failed with exit code {proc.returncode}"
                         + (f": {said}" if said else ""),
                         cmd=printable, stderr=proc.stderr or proc.stdout)
    return proc


def _last_line(text):
    for line in reversed((text or "").splitlines()):
        if line.strip():
            return line.strip()
    return ""
