"""The errors a stage raises, which the layers below the driver raise too: StageError names the stage, the command and the
artifact it stopped on; the subclasses name a refusal's Reason, the checks the harness makes, a scratchpad overflow."""
from .stop import Reason, Refusal


class StageError(RuntimeError):
    def __init__(self, stage, message, cmd=None, stderr=None, artifact=None):
        super().__init__(message)
        self.stage = stage
        self.cmd = cmd
        self.stderr = stderr
        self.artifact = artifact


class ExpectIrMismatch(StageError):
    """An artifact's op counts differ from the kernel's expect_ir, or could not be counted: a check
    the harness makes, so it is never the stop a refuse, blocked or open kernel declares."""

    HEADLINE = "AN expect_ir COUNT DIFFERS"


class SpadOverflow(StageError, Refusal):
    """The kernel's tiles take `usage` bytes of each lane's scratchpad, over `budget`: the tile is
    bigger than the machine, and the caller that chose it can shrink it by usage / budget."""

    reason = Reason.SPAD_OVERFLOW

    def __init__(self, stage, message, usage, budget, **kw):
        super().__init__(stage, message, **kw)
        self.usage = usage
        self.budget = budget


class TritonPassFailed(StageError, Refusal):
    """The triton-compile worker exited non-zero: a C++ refusal and a C++ crash are one reason until
    the worker can tell them apart (#260 D8)."""
    reason = Reason.TRITON_PASS_FAILED


class WorkerRefused(StageError, Refusal):
    """A worker process refused on purpose and wrote down why (contract.stop.record)."""

    def __init__(self, reason, stage, message, **kw):
        super().__init__(stage, message, **kw)
        self.reason = reason
