"""alternative: the tpu target's host alternative of a unit group, kept as attributes on the ops a rule emits for one semantic op
(unit_group on its effectful ops, alternative on its anchor, alt_operand on the ops defining the semantic
operands, alt_result on the op defining a replaced result). Nothing is added to the IR that a pass could move."""
import mlir.ir as ir

from ...dialect.pytorchsim import effects_of
from .pytorchsim_tpu import DIALECT
from ...passes.utils.ir_utils import producer, walk
from ...passes.utils.unit_groups import ALTERNATIVE, ATTRS, GROUP, OPERAND, RESULT  # noqa: F401

def _attr(x):
    """A python value as an attribute: bool, int, str, list, dict or an attribute itself."""
    if isinstance(x, ir.Attribute):
        return x
    if isinstance(x, bool):
        return ir.BoolAttr.get(x)
    if isinstance(x, int):
        return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), x)
    if isinstance(x, str):
        return ir.StringAttr.get(x)
    if isinstance(x, dict):
        return ir.DictAttr.get({k: _attr(v) for k, v in x.items()})
    return ir.ArrayAttr.get([_attr(v) for v in x])

def _root(op):
    while op.parent is not None:
        op = op.parent
    return op

def effectful(op, unit_only=False):
    """Whether `op` is a unit op (or, unless `unit_only`, another op with effects) and holds no region."""
    o = getattr(op, "operation", op)
    if len(o.regions) or (unit_only and not o.name.startswith(DIALECT + ".")):
        return False
    return effects_of(o) != frozenset()

def _new_ops(block, before):
    out = []
    for o in [x.operation for x in block.operations]:
        if o not in before:
            out.append(o)
            out.extend(walk(o))
    return out

def stamp(op, group):
    op.attributes[GROUP] = _attr(group)

def append(op, name, entry):
    """`entry` added to the list attribute `name` of `op`."""
    old = list(ir.ArrayAttr(op.attributes[name])) if name in op.attributes else []
    op.attributes[name] = ir.ArrayAttr.get(old + [_attr(entry)])

class Group:
    """The ops a rule emits into `block` for the semantic op `op`, from `begin` to `finish`."""

    def __init__(self, op, block=None):
        op = op.operation if hasattr(op, "operation") else op
        self.op, self.block = op, block or op.block
        self.before = {x.operation for x in self.block.operations}
        self.number = 1 + max([int(ir.IntegerAttr(o.attributes[GROUP]).value) for o in walk(_root(op))
                               if GROUP in o.attributes] or [0])
        self.roles = []
        self.fenced = 0
        self.spec = {"op": op.name,
                     "attrs": {op.attributes[i].name: op.attributes[i].attr for i in range(len(op.attributes))},
                     "results": [str(r.type) for r in op.results]}

    def operand(self, value, role):
        """The semantic operand `value` (a buffer) named `role`."""
        self.roles.append((value, role))

    def value(self, v):
        """The index `v` as an integer when constant, else the role it is fenced under (a stamped pure op)."""
        from ...passes.utils.ir_utils import const_int
        got = v if isinstance(v, int) else const_int(v)
        if got is not None:
            return got
        role = f"v{self.fenced}"
        self.fenced += 1
        fence = ir.Operation.create("pytorchsim.fusion_fence", results=[v.type], operands=[v])
        stamp(fence, self.number)
        append(fence, OPERAND, [self.number, role])
        return role

    def carry(self, vec, v, role):
        """The index `v` stated as `role` of the op that gave `vec`: an i32 of it put into `vec` by stamped pure ops,
        so a copy of that op (a rebuilt loop's) is paired with its own index by what reads its result."""
        cast = ir.Operation.create("arith.index_cast", results=[ir.IntegerType.get_signless(32)], operands=[v])
        carrier = ir.Operation.create("vector.insert", results=[vec.type], operands=[cast.results[0], vec],
                                      attributes={"static_position": ir.DenseI64ArrayAttr.get([0])})
        for o in (cast, carrier):
            stamp(o, self.number)
        append(carrier, OPERAND, [self.number, role, 0])

    def consumes(self, op, role, index):
        """The operand `index` of the group's op `op` is the semantic operand `role` (a vector)."""
        append(op.operation if hasattr(op, "operation") else op, OPERAND, [self.number, role, index])

    def finish(self, unit_only=False, ops=None, more=(), **extras):
        """Stamp the emitted effectful ops, put the alternative on the first of them, the roles on their ops; the
        stamped ops, or none (no alternative then)."""
        if ops is None:
            ops = [o for o in _new_ops(self.block, self.before) if effectful(o, unit_only)]
        ops = list(ops) + list(more)
        if not ops:
            raise RuntimeError(f"{self.spec['op']} was lowered to no effectful op: its alternative has no anchor")
        for o in ops:
            stamp(o, self.number)
        spec = dict(self.spec, **extras)
        ops[0].attributes[ALTERNATIVE] = _attr(spec)
        for value, role in self.roles:
            p = producer(value)
            if p is None:
                with ir.InsertionPoint(ops[0]), ops[0].location:
                    p = ir.Operation.create("pytorchsim.fusion_fence", results=[value.type], operands=[value])
                stamp(p, self.number)
            append(p, OPERAND, [self.number, role])
        return ops

    def result(self, op, k, **extras):
        """`op` defines what replaced result `k` of the semantic op."""
        entry = [self.number, k] + ([dict(extras)] if extras else [])
        append(op, RESULT, entry)

class inherit:
    """The ops a rewrite emits for `op`, a unit op of a group, carry its group; the first effectful one its alternative
    and result marks, the roles stay where they were."""

    def __init__(self, op):
        self.op = op.operation if hasattr(op, "operation") else op

    def __enter__(self):
        self.group = GROUP in self.op.attributes
        if self.group:
            self.carried = {n: self.op.attributes[n] for n in (GROUP, ALTERNATIVE, RESULT, OPERAND) if n in self.op.attributes}
            self.block = self.op.block
            self.before = {x.operation for x in self.block.operations}
        return self

    def __exit__(self, kind, *_):
        if not self.group or kind is not None:
            return
        ops = [o for o in _new_ops(self.block, self.before) if effectful(o)]
        if not ops:
            return
        for o in ops:
            o.attributes[GROUP] = self.carried[GROUP]
        for name in (ALTERNATIVE, RESULT, OPERAND):
            if name in self.carried:
                ops[0].attributes[name] = self.carried[name]
