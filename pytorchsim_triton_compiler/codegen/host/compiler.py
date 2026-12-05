"""HostCodegen: TO_LLVM lowers to plain LLVM over the host's memory (every lane run in turn, the scratchpad a
plain array, each DMA a copy loop), build links a native executable of the machine it runs on."""
from ..base import Codegen


class HostCodegen(Codegen):
    LAUNCHER = "runtime.host"
    RECIPE = ["10-lowered.mlir -> mlir-translate -> opt -O3 -> llc -O3 -mcpu=native (the machine it runs on), with the C driver and the tensors' loader -> gcc -> 11-<kernel>.host, kernel.json"]

    @property
    def TO_LLVM(self):
        from ...passes.transforms import lower_runtime_attributes, materialize_spad_buffers
        from . import (
            lane_loops, pytorchsim_to_llvm, restore_alternatives, semantic_ops, spad_to_host_memory, transfers_to_copies, widen_lowp)
        return [restore_alternatives, lower_runtime_attributes, materialize_spad_buffers, transfers_to_copies, semantic_ops, lane_loops,
                spad_to_host_memory, widen_lowp, pytorchsim_to_llvm]

    @property
    def REFUSALS(self):
        from .restore_alternatives import NotRestorable
        from .spad import SpadNotHostable
        return (NotRestorable, SpadNotHostable)

    def build(self, ctx):
        from .build import build_kernel_object
        return build_kernel_object(ctx)
