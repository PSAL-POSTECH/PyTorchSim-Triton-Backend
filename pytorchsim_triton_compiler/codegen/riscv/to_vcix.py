"""convert-to-vcix: every unit op of the target written as the VCIX instruction it is, by the encoder the
target states for it in Target.TO_VCIX, where it stands."""
from ...targets import target
from ...passes.utils.ir_utils import walk
from ...passes import pass_name

NAME = pass_name(__name__)


def __getattr__(name):
    """MARKERS: the unit ops the target encodes."""
    if name == "MARKERS":
        return tuple(sorted(target().TO_VCIX))
    raise AttributeError(name)


def encode(module, subtarget):
    """`module`'s unit ops and kernel vcix written as VCIX instructions, in place, as TO_LLVM's first
    passes do: what the TOG reads, which 3-target-specific.mlir does not hold."""
    from mlir.ir import Location
    from . import pytorchsim_extern_to_vcix
    with module.context, Location.unknown():
        run(module)
        pytorchsim_extern_to_vcix.run(module, subtarget=subtarget)


def run(module, **_):
    from mlir.ir import InsertionPoint
    encoders = target().TO_VCIX
    for op in [o for o in walk(module.operation) if o.name in encoders]:
        with InsertionPoint(op), op.location:
            encoders[op.name](op)
