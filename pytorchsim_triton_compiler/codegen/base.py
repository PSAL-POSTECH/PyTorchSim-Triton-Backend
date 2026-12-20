"""What a codegen answers (Codegen), the base of the one class each codegen's compiler.py defines, as
targets/compiler.py's Target is for an accelerator; codegen() makes the one a run's target names (Target.CODEGEN)."""
import abc


class Codegen(abc.ABC):
    """The ISA, the memory model and the runtime the lowered kernel is built for."""

    @property
    def NAME(self):
        """The directory of this codegen's package, which prefixes its passes' dumps."""
        return type(self).__module__.split(".")[-2]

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
        """The passes the codegen step runs over 3-target-specific.mlir, in order, each a module with run(module, **opts); the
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
