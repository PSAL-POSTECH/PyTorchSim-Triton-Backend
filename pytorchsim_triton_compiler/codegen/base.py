"""What a codegen answers (Codegen), the base of the one class each codegen's compiler.py defines, as
targets/compiler.py's Target is for an accelerator; codegen() makes the one a run's target names (Target.CODEGEN)."""
import abc


class Codegen(abc.ABC):
    """The ISA, the memory model and the runtime the lowered kernel is built for."""

    @property
    def NAME(self):
        """The directory of this codegen's package, which prefixes its passes' dumps."""
        return type(self).__module__.split(".")[-2]

    RETRIES = False
    """Whether a build may be judged and built again at narrower widths (judge, retry_failed), and the kernel's records
    erased for that judgement; none for a codegen that builds once."""

    @property
    def CHECKS(self):
        """What TO_LLVM's output must hold, checked once it is done (the pipeline's invariant checks, not passes):
        modules with run(module, subtarget=...); none here."""
        return ()

    DIALECTS = ("llvm", "builtin", "func")
    """The dialects the lowered module may hold, and no other."""

    def unlowered_math(self, names):
        """Which of the op names `names` this codegen has no instruction for; none, where it computes every one."""
        return []

    @property
    @abc.abstractmethod
    def TO_LLVM(self):
        """The passes the target-specific step runs after 3-target-specific.mlir, in order, each a module with run(module, **opts); the
        last lowers to the LLVM dialect and returns the scratchpad reservations."""

    @property
    def REFUSALS(self):
        """The exceptions of TO_LLVM's passes that end the lower stage as a compile error."""
        return ()

    @abc.abstractmethod
    def build(self, ctx):
        """Step codegen: 4-codegen.mlir to the kernel object (the executable and kernel.json)."""

    @property
    @abc.abstractmethod
    def LAUNCHER(self):
        """The module, under this package's root, whose launch() runs the kernel object."""

    @property
    @abc.abstractmethod
    def RECIPE(self):
        """What step codegen does, as a line of --list-stages."""

    def judge(self, ctx):
        """After a build whose widths are not settled (ctx.loops_settled): (the step to build again from, why)
        to build again, or None when this build stands; none here (one build, nothing to judge)."""
        return None

    def retry_failed(self, ctx, error):
        """After a build that failed with `error`: (the step to build again from, what was changed) to
        build again, or None when the failure stands; none here."""
        return None

    def settled(self, ctx):
        """Whether the kernel's 4-codegen.mlir was built with its widths settled, for a run resumed past
        target-specific; no widths to settle here."""
        return False
