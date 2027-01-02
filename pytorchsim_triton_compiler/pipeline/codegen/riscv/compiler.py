"""RiscvCodegen: PASSES encode the kernel's vcix, lower to the LLVM dialect and reserve .spad; run links the QEMU ELF."""
from ...stage import Stage
from ...common import pytorchsim_extern_to_vcix
from .. import to_llvm
from ...common import materialize_scratchpad_buffers
from ...target_specific.tpu import lower_runtime_attributes
from . import eliminate_togsim_records, reserve_scratchpad


class RiscvCodegen(Stage):
    PASSES = (pytorchsim_extern_to_vcix, lower_runtime_attributes, materialize_scratchpad_buffers,
              eliminate_togsim_records, to_llvm, reserve_scratchpad)
    DIALECTS = ("llvm", "builtin", "func", "vcix")
    LAUNCHER = "runtime.qemu"

    def prepare(self, ctx):
        """The driver's tensor_placement.c compiled, and llc asked whether it honours the machine."""
        from .build import prepare
        prepare(ctx)

    def run(self, ctx):
        """4-codegen.mlir + the C driver -> codegen/<kernel>.elf, kernel.json"""
        from .build import build_kernel_object
        return build_kernel_object(ctx)
