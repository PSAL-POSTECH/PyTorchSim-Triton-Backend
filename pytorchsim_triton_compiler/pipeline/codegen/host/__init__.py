"""The host codegen: what the host target (pipeline/target_specific/host) leaves -- plain loops, memref, arith and vector over the host's
memory -- made LLVM for the machine it runs on (bf16 and fp8 as QEMU rounds them) and built into a native executable that
writes the outputs and the runtime attribute records a QEMU run writes. Functional only: no TOG, no cycles."""
