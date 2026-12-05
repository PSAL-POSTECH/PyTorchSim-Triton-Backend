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
