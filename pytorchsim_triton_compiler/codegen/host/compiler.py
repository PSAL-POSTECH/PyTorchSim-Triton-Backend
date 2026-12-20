"""HostCodegen: TO_LLVM widens bf16 and fp8 and lowers to LLVM for the machine it runs on; build makes the native executable."""
from ..base import Codegen


class HostCodegen(Codegen):
    LAUNCHER = "runtime.host"
    RECIPE = ["4-codegen.mlir + the C driver -> codegen/<kernel>.exe, kernel.json"]

    @property
    def TO_LLVM(self):
        from . import pytorchsim_to_llvm, widen_lowp
        return [widen_lowp, pytorchsim_to_llvm]

    def build(self, ctx):
        from ...contract import host_cpu
        from .build import build
        host_cpu.target()
        return build(ctx, ctx.path("4-codegen.mlir"))
