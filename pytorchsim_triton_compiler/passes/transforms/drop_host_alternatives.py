"""pytorchsim-drop-host-alternatives: the host alternative attributes (targets/tpu/alternative.py) stripped from every
op and the fences and carriers that carried a role erased, so what is lowered below here is the IR without them."""
from ..utils.unit_groups import ATTRS, GROUP
from ..utils.ir_utils import walk
from .. import pass_name

NAME = pass_name(__name__)
CARRIERS = ("vector.insert", "arith.index_cast")


def run(module, **_):
    """Every ATTRS attribute off every op of `module`."""
    for op in reversed(walk(module.operation)):
        if op.name in CARRIERS and GROUP in op.attributes:
            op.erase()
    for op in walk(module.operation):
        if op.name == "pytorchsim.fusion_fence" and GROUP in op.attributes:
            op.results[0].replace_all_uses_with(op.operands[0])
            op.erase()
            continue
        for name in ATTRS:
            if name in op.attributes:
                del op.attributes[name]
    return module
