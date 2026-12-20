"""What every stage shares: the context it runs in, and how it runs a tool. Its own module so the stage modules
and the suite's stages can import it without importing pipeline, which imports them."""
import os
import subprocess
import time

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


class Ctx:
    """One compile: the kernel, its workdir and log."""

    def __init__(self, spec, kernel_path, workdir, verbose=False):
        self.spec = spec
        self.kernel_path = os.path.abspath(kernel_path)
        self.workdir = os.path.abspath(workdir)
        self.verbose = verbose
        self.dump_passes = dump_passes_asked()  # each pass's IR to passes/<layer>/
        self.grid_bound = tuple(getattr(spec, "grid", ()))  # the size per axis the compile assumes
        os.makedirs(self.workdir, exist_ok=True)
        self.log_path = os.path.join(self.workdir, "stage.log")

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


class Finished:
    """A tool another way already ran (frontend_server.served), as finish_tool reads a Running."""

    def __init__(self, ctx, cmd, done, seconds, how):
        self.cmd, self.printable, self._done = cmd, " ".join(str(c) for c in cmd), done
        ctx.log(f"$ {self.printable}")
        ctx.log(f"[{how}]")
        timer.PROF.add_tool(cmd[0], seconds)

    def wait(self):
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
