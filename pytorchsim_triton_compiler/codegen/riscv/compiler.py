"""RiscvCodegen: TO_LLVM lowers to RVV and reserves .spad, build links the ELF QEMU runs."""
from ..base import Codegen


class RiscvCodegen(Codegen):
    LAUNCHER = "runtime.qemu"
    RECIPE = ["10-lowered.mlir + the C driver -> 11-<kernel>.elf, kernel.json"]

    @property
    def TO_LLVM(self):
        from ...passes.transforms import lower_runtime_attributes, materialize_spad_buffers
        from . import pytorchsim_to_llvm, transfers_to_dma
        return [lower_runtime_attributes, materialize_spad_buffers, transfers_to_dma, pytorchsim_to_llvm]

    @property
    def REFUSALS(self):
        from . import pytorchsim_to_llvm
        return (pytorchsim_to_llvm.SpadReservationRefused,)

    def build(self, ctx):
        from .build import build_kernel_object
        return build_kernel_object(ctx)
