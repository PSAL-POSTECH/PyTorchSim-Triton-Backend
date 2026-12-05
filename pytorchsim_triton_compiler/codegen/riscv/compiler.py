"""RiscvCodegen: TO_LLVM encodes the unit ops as VCIX, lowers to RVV and reserves .spad, build links the ELF QEMU runs."""
from ..base import Codegen


class RiscvCodegen(Codegen):
    LAUNCHER = "runtime.qemu"
    RECIPE = ["10-lowered.mlir + the C driver -> 11-<kernel>.elf, kernel.json"]

    @property
    def TO_LLVM(self):
        from ...passes.transforms import drop_host_alternatives, lower_runtime_attributes, materialize_spad_buffers
        from . import pytorchsim_extern_to_vcix, pytorchsim_to_llvm, to_vcix, transfers_to_dma
        return [drop_host_alternatives, to_vcix, pytorchsim_extern_to_vcix, lower_runtime_attributes, materialize_spad_buffers,
                transfers_to_dma, pytorchsim_to_llvm]

    @property
    def LLVM_CHECKS(self):
        from ...passes.analysis import verify_lane_values_stay_vector
        return [verify_lane_values_stay_vector]

    @property
    def REFUSALS(self):
        from . import pytorchsim_to_llvm
        return (pytorchsim_to_llvm.SpadReservationRefused,)

    def build(self, ctx):
        from .build import build_kernel_object
        return build_kernel_object(ctx)

    def judge(self, ctx):
        from . import retry
        return retry.judge(ctx)

    def retry_failed(self, ctx, error):
        from . import retry
        return retry.retry_failed(ctx, error)

    def settled(self, ctx):
        from . import retry
        return retry.settled(ctx)
