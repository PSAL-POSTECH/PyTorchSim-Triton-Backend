"""HostCodegen: PASSES lower to LLVM for the machine it runs on; run makes the native executable."""
from ...driver.stage import Stage
from ...passes.conversion import to_llvm


class HostCodegen(Stage):
    PASSES = (to_llvm,)
    DIALECTS = ("llvm", "builtin", "func")
    LAUNCHER = "runtime.host"

    def run(self, ctx):
        """4-codegen.mlir + the C driver -> codegen/<kernel>.exe, kernel.json"""
        from ...contract import host_cpu
        from .build import build
        host_cpu.target()
        return build(ctx, ctx.path("4-codegen.mlir"))
