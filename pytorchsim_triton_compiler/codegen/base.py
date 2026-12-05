"""What a codegen answers (Codegen), the base of the one class each codegen's compiler.py defines, as
targets/compiler.py's Target is for an accelerator; codegen() makes it from the machine file's `codegen`."""
import abc


class Codegen(abc.ABC):
    """The ISA, the memory model and the runtime the lowered kernel is built for."""

    @property
    @abc.abstractmethod
    def TO_LLVM(self):
        """The passes lower runs after 09-custom.mlir, in order, each a module with run(module, **opts); the
        last lowers to the LLVM dialect and returns the scratchpad reservations."""

    @property
    def LLVM_CHECKS(self):
        """The checks lower runs on the module TO_LLVM leaves, each a module with run(module, **opts); none here."""
        return ()

    @property
    def REFUSALS(self):
        """The exceptions of TO_LLVM's passes that end the lower stage as a compile error."""
        return ()

    @abc.abstractmethod
    def build(self, ctx):
        """Stage binary: 10-lowered.mlir to the kernel object (the executable and kernel.json)."""

    @property
    @abc.abstractmethod
    def LAUNCHER(self):
        """The module, under this package's root, whose launch() runs the kernel object."""

    @property
    @abc.abstractmethod
    def RECIPE(self):
        """What stage binary does, as a line of --list-stages."""

    def judge(self, ctx):
        """After a build whose widths are not settled (ctx.loops_settled): (the step to build again from, why)
        to build again, or None when this build stands; none here (one build, nothing to judge)."""
        return None

    def retry_failed(self, ctx, error):
        """After a build that failed with `error`: (the step to build again from, what was changed) to
        build again, or None when the failure stands; none here."""
        return None

    def settled(self, ctx):
        """Whether the kernel's 10-lowered.mlir was built with its widths settled, for a run resumed past
        lower; no widths to settle here."""
        return False
