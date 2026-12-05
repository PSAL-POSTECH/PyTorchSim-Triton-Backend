"""convert-to-vcix: every unit op of the target written as the VCIX instruction it is, by the encoder this
codegen holds for the target's ops (vcix_<target>.TO_VCIX), where it stands."""
import importlib

from ...targets import target_name
from ...passes.utils.ir_utils import walk
from ...passes import pass_name

NAME = pass_name(__name__)


def _encoders(subtarget=None):
    from ...driver import machine
    from ...targets.compiler import PassGateError
    name = target_name(subtarget or machine.subtarget())
    try:
        return importlib.import_module(f"{__package__}.vcix_{name}").TO_VCIX
    except ModuleNotFoundError as e:
        raise PassGateError(f"{NAME}: this codegen has no encoders for target {name}: "
                            f"codegen/riscv/vcix_{name}.py is missing ({e})") from e


def __getattr__(name):
    """MARKERS: the unit ops the target's encoders write."""
    if name == "MARKERS":
        return tuple(sorted(_encoders()))
    raise AttributeError(name)


def run(module, subtarget=None, **_):
    from mlir.ir import InsertionPoint
    encoders = _encoders(subtarget)
    for op in [o for o in walk(module.operation) if o.name in encoders]:
        with InsertionPoint(op), op.location:
            encoders[op.name](op)
