"""A stage of a compile, or a part of one, run in parallel with the rest in a forked process. It starts from this
process's memory and the workdir's files, and what it makes is files. What it logs, prints and times is given when it is
taken, where the part would have run, so a run's log reads the same either way.

One that fails reports nothing: what it wrote goes, and the caller does that part itself, where its error is raised with
its cause and its command as it is without this. A fork copies the thread that calls it and no other, so only a driver
whose process is its own asks for it (Ctx.forks)."""
import gc
import glob
import os
import pickle
import shutil
import signal
import sys
import tempfile
import traceback

from . import timer

_FDS = []
"""The pipes this process holds to those it forked, and to the one that forked it: a fork closes them, for a pipe ends
when the last process holding it does."""


def may_fork():
    """Whether this process may run on more than one CPU."""
    return hasattr(os, "fork") and len(os.sched_getaffinity(0)) > 1


def start(ctx, work, writes=()):
    """`work` begun in a ParallelStage; None where no process can be made, and the caller does it itself."""
    try:
        return ParallelStage(ctx, work, writes)
    except OSError:
        return None


class ParallelStage:
    """`work(self)` running in a forked process. `writes`: globs, under the workdir, of the files it makes."""

    def __init__(self, ctx, work, writes=()):
        self.ctx, self.writes, self.why = ctx, writes, ""
        self._before = set(self._written())
        self._said = tempfile.TemporaryFile()
        hear, self._tell = os.pipe()
        self._result, give = os.pipe()
        sys.stdout.flush()
        sys.stderr.flush()
        first = not getattr(ctx, "in_parallel_stage", False)  # one it forks in turn stays in its group
        self._pid = os.fork()
        if not self._pid:
            self._do(work, hear, give, first)
        self._group = first
        if first:
            _own_group(self._pid)
        os.close(hear)
        os.close(give)
        _FDS.extend((self._tell, self._result))

    def _do(self, work, hear, give, first):
        """In the forked process: the work, its result handed over, and no way back."""
        code = 1
        try:
            if first:
                _own_group(0)
            for fd in (self._tell, self._result, *_FDS):
                os.close(fd)
            _FDS[:] = [hear, give]
            self._hear = hear
            os.dup2(self._said.fileno(), 1)
            os.dup2(self._said.fileno(), 2)
            gc.freeze()             # what the other process made is not looked through, nor its pages copied
            logged = []
            self.ctx.in_parallel_stage = True
            self.ctx.log = lambda msg: logged.append(("log", msg))
            self.ctx.warn = lambda msg: logged.append(("warn", msg))
            timer.PROF.stages, timer.PROF.passes, timer.PROF.tools = [], {}, {}
            value = work(self)
            sys.stdout.flush()
            sys.stderr.flush()
            with os.fdopen(give, "wb") as f:
                pickle.dump((value, logged, timer.PROF.passes, timer.PROF.tools), f)
            code = 0
        except BaseException:       # noqa: BLE001 -- the caller does the work again and raises it
            traceback.print_exc()
            sys.stderr.flush()
        finally:
            os._exit(code)

    def go(self):
        """Tell the work what it waits for is there."""
        try:
            os.write(self._tell, b"!")
        except BrokenPipeError:     # it has failed: take() says so
            pass

    def wait_for_go(self):
        """In the work: until go(); an error when it will not come."""
        if not os.read(self._hear, 1):
            raise RuntimeError("the compile that forked this has stopped")

    def take(self):
        """(what the work returned,) once it is done, what it logged, printed and timed given here; None when it failed."""
        try:
            with os.fdopen(os.dup(self._result), "rb") as f:
                value, logged, passes, tools = pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            self.stop()
            return None
        self._reap()
        self._said.seek(0)
        sys.stdout.write(self._said.read().decode(errors="replace"))
        for how, msg in logged:
            getattr(self.ctx, how)(msg)
        timer.PROF.add(passes, tools)
        return (value,)

    def stop(self):
        """End it, if it has not been taken, and remove what it wrote that was not there before."""
        if self._pid is None:
            return
        try:
            (os.killpg if self._group else os.kill)(self._pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self._reap()
        self._said.seek(0)
        self.why = self._said.read().decode(errors="replace")
        for path in set(self._written()) - self._before:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)

    def _reap(self):
        os.waitpid(self._pid, 0)
        self._pid = None
        for fd in (self._tell, self._result):
            _FDS.remove(fd)
            os.close(fd)

    def _written(self):
        return [p for pattern in self.writes for p in glob.glob(self.ctx.path(pattern))]


def _own_group(pid):
    """Process `pid` (0: this one) made a group of its own, which stop() ends with the tools it runs."""
    try:
        os.setpgid(pid, 0)
    except (PermissionError, ProcessLookupError):       # the other side did, or it is gone
        pass


def take_or_do(part, ctx, do):
    """What `part`, a ParallelStage or None, made; do()'s where there is none or it failed."""
    if part is not None:
        got = part.take()
        if got is not None:
            return got[0]
    value = do()
    if part is not None:
        ctx.log(f"done here after it failed in a forked process:\n{part.why}")
    return value
