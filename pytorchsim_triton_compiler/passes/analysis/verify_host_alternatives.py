"""pytorchsim-verify-host-alternatives: after TO_CUSTOM, every unit group has an anchor carrying its alternative
(the copies a pipelined loop makes say the same), every role and result mark names a group that is there, and every
role a mark's extras name is stated by an op of its group."""
import mlir.ir as ir

from ..utils.unit_groups import ALTERNATIVE, GROUP, OPERAND, RESULT
from ..utils.ir_utils import walk
from .. import pass_name

NAME = pass_name(__name__)


def _strings(extras):
    """The strings of a mark's extras, those in its lists too."""
    out = []
    for i in range(len(extras)):
        v = extras[i].attr
        try:
            items = list(ir.ArrayAttr(v))
        except ValueError:
            items = [v]
        for x in items:
            try:
                out.append(ir.StringAttr(x).value)
            except ValueError:
                pass
    return out


def run(module, **_):
    """The groups, anchors and marks of `module`, refused where one does not resolve."""
    groups, anchors, marks, roles, named = set(), {}, set(), set(), []
    for op in walk(module.operation):
        if GROUP in op.attributes:
            groups.add(ir.IntegerAttr(op.attributes[GROUP]).value)
        if ALTERNATIVE in op.attributes:
            anchors.setdefault(ir.IntegerAttr(op.attributes[GROUP]).value, set()).add(str(op.attributes[ALTERNATIVE]))
        for name in (OPERAND, RESULT):
            if name in op.attributes:
                marks.update(ir.IntegerAttr(ir.ArrayAttr(m)[0]).value for m in ir.ArrayAttr(op.attributes[name]))
        for m in ir.ArrayAttr(op.attributes[OPERAND]) if OPERAND in op.attributes else []:
            m = ir.ArrayAttr(m)
            roles.add((ir.IntegerAttr(m[0]).value, ir.StringAttr(m[1]).value))
        for m in ir.ArrayAttr(op.attributes[RESULT]) if RESULT in op.attributes else []:
            m = ir.ArrayAttr(m)
            if len(m) > 2:
                named += [(ir.IntegerAttr(m[0]).value, r) for r in _strings(ir.DictAttr(m[2]))]
    for n in sorted(groups - set(anchors)):
        raise RuntimeError(f"{NAME}: unit group {n} has no anchor carrying its alternative")
    for n, specs in anchors.items():
        if len(specs) != 1:
            raise RuntimeError(f"{NAME}: unit group {n} has {len(specs)} different alternatives")
    for n in sorted(marks - groups):
        raise RuntimeError(f"{NAME}: a role or result mark names unit group {n}, which no op carries")
    for n, role in named:
        if (n, role) not in roles:
            raise RuntimeError(f"{NAME}: a result mark of unit group {n} names the role {role}, which no op states")
    return module
