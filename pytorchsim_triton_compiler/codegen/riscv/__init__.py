"""RISC-V codegen: RVV with the scratchpad in .spad, linked with the C driver (musl) and run by QEMU linux-user."""


def encode_vcix(module, subtarget=None):
    """`module`'s unit ops and kernel vcix written as VCIX instructions, in place: what the TOG reads, which
    09-custom.mlir does not hold yet. A pass runs only when one of its MARKERS is in the module, so a module
    already encoded is left as it is."""
    from ...driver import machine
    from ...passes.lower import ops_held
    from . import pytorchsim_extern_to_vcix, to_vcix
    subtarget = subtarget or machine.subtarget()
    from mlir.ir import Location
    with module.context, Location.unknown():
        for p in (to_vcix, pytorchsim_extern_to_vcix):
            if not ops_held(module).isdisjoint(p.MARKERS):
                p.run(module, subtarget=subtarget)
