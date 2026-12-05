"""pytorchsim-verify-host-alternatives: after TO_CUSTOM, every unit group has an anchor carrying its alternative
(the copies a pipelined loop makes say the same), and every role and result mark names a group that is there."""
from ..utils.unit_groups import ALTERNATIVE, GROUP, OPERAND, RESULT
from ..utils.ir_utils import walk
from .. import pass_name

NAME = pass_name(__name__)


def run(module, **_):
    """The groups, anchors and marks of `module`, refused where one does not resolve."""
    import mlir.ir as ir
    groups, anchors, marks = set(), {}, set()
    for op in walk(module.operation):
        if GROUP in op.attributes:
            groups.add(ir.IntegerAttr(op.attributes[GROUP]).value)
        if ALTERNATIVE in op.attributes:
            anchors.setdefault(ir.IntegerAttr(op.attributes[GROUP]).value, set()).add(str(op.attributes[ALTERNATIVE]))
        for name in (OPERAND, RESULT):
            if name in op.attributes:
                marks.update(ir.IntegerAttr(ir.ArrayAttr(m)[0]).value for m in ir.ArrayAttr(op.attributes[name]))
    for n in sorted(groups - set(anchors)):
        raise RuntimeError(f"{NAME}: unit group {n} has no anchor carrying its alternative")
    for n, specs in anchors.items():
        if len(specs) != 1:
            raise RuntimeError(f"{NAME}: unit group {n} has {len(specs)} different alternatives")
    for n in sorted(marks - groups):
        raise RuntimeError(f"{NAME}: a role or result mark names unit group {n}, which no op carries")
    return module
