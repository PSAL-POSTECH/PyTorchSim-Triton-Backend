"""RiscvCodegen: TO_LLVM encodes the kernel's vcix, lowers to the LLVM dialect and reserves .spad; build links the QEMU ELF."""
from ..base import Codegen


class RiscvCodegen(Codegen):
    LAUNCHER = "runtime.qemu"
    DIALECTS = ("llvm", "builtin", "func", "vcix")
    RECIPE = ["4-codegen.mlir + the C driver -> codegen/<kernel>.elf, kernel.json"]

    @property
    def CHECKS(self):
        """The scratchpad's containment is no check here: materialize-scratchpad-buffers runs verify_scratchpad_containment first."""
        from ...passes.analysis import verify_lane_values_stay_vector
        return [verify_lane_values_stay_vector]

    def unlowered_math(self, names):
        from ...passes.lower import unlowered_math
        return unlowered_math(names)

    @property
    def TO_LLVM(self):
        from ...passes.conversion import pytorchsim_extern_to_vcix, to_llvm
        from ...passes.transforms import lower_runtime_attributes, materialize_scratchpad_buffers
        from . import eliminate_togsim_records, reserve_scratchpad
        return [pytorchsim_extern_to_vcix, lower_runtime_attributes, materialize_scratchpad_buffers,
                eliminate_togsim_records, to_llvm, reserve_scratchpad]

    @property
    def REFUSALS(self):
        from . import reserve_scratchpad
        return (reserve_scratchpad.ScratchpadReservationRefused,)

    def build(self, ctx):
        from .build import build_kernel_object
        return build_kernel_object(ctx)
