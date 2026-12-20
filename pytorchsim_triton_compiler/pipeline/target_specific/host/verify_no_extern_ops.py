"""host-verify-no-extern-ops: a kernel's own accelerator instruction (a pytorchsim_extern op) is refused, the host
having no definition of it to run."""
from ....contract.stop import Reason, Refused
from ....support.ir_utils import ops_held

CHECK = True


def run(module, **_):
    extern = sorted(n for n in ops_held(module) if n.split(".")[0] == "pytorchsim_extern")
    if extern:
        raise Refused(Reason.EXTERN_OP_NOT_ON_HOST,
                      f"{', '.join(extern)}: the host has no definition of an accelerator's own instruction")
    return module
