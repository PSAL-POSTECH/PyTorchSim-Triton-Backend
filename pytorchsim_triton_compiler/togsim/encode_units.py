"""togsim-encode-units: the unit ops and kernel vcix of 3-target-specific.mlir written as VCIX instructions,
as TO_LLVM's first passes do."""
from ..codegen.riscv.to_vcix import encode


def run(module, state):
    encode(module, state.subtarget)
