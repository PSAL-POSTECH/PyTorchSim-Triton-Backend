"""convert-restore-alternatives: the semantic op each unit group stands for, put back where the group is. A group of
pytorchsim_tpu ops (one `pytorchsim.unit_group`) states, on its anchor, the op it implements and, on the ops that define
or consume its operands and on the unit ops whose results stand for its results, the roles and the marks to rebuild it
from; the host has no unit, so each marked result is replaced by what the semantic op gives there, and the group's unit
ops, the attributes and the glue left without users go."""
from mlir.dialects import arith, memref
from mlir.ir import (
    AffineMap, AffineMapAttr, ArrayAttr, BoolAttr, Attribute, DenseI32ArrayAttr, DenseI64ArrayAttr, DictAttr, F32Type, Type, FloatType, InsertionPoint, IntegerAttr, IntegerType, Operation, StringAttr,
    VectorType)

from ...passes import pass_name
from ...passes.utils.ir_utils import funcs, walk
from ...passes.utils.unit_groups import ALTERNATIVE, ATTRS, GROUP, OPERAND, RESULT

NAME = pass_name(__name__)


class NotRestorable(Exception):
    """A group whose semantic op this host cannot put back."""


class Refused(NotRestorable):
    """A kernel this host does not run by design: it states what only a Spike run holds."""


def _refuse_unrunnable(module):
    """A user-written pytorchsim_extern.vcix (an instruction no alternative states) or a pointer tile (indices that are
    one Spike run's absolute addresses) is refused by name."""
    from ...dialect.pytorchsim import DRAM_ARG_POINTER_TILE
    from ...dialect.pytorchsim_extern import VcixOp
    for o in walk(module.operation):
        if o.name == VcixOp.OPERATION_NAME:
            raise Refused(f"{o.name}: a kernel's own vcix has no host alternative, the host runs no custom instruction")
        if o.name == "pytorchsim.transfer" and "dram_arg" in o.attributes \
                and _int(o.attributes["dram_arg"]) == DRAM_ARG_POINTER_TILE:
            raise Refused("a pointer tile's indices are the absolute addresses of one Spike run; the host has none")


def _int(a):
    return IntegerAttr(a).value


def _entries(op, name):
    """The (group, role-or-k, rest...) entries of attribute `name` of `op`, each as a python list."""
    if name not in op.attributes:
        return []
    out = []
    for e in ArrayAttr(op.attributes[name]):
        e = ArrayAttr(e)
        row = []
        for x in e:
            try:
                row.append(_int(x))
            except (ValueError, TypeError):
                try:
                    row.append(StringAttr(x).value)
                except (ValueError, TypeError):
                    row.append(DictAttr(x))
        out.append(row)
    return out


class _Groups:
    def __init__(self, module):
        self.alt, self.members = {}, {}
        for o in walk(module.operation):
            if GROUP in o.attributes:
                n = _int(o.attributes[GROUP])
                self.members.setdefault(n, []).append(o)
                if ALTERNATIVE in o.attributes:
                    self.alt.setdefault(n, DictAttr(o.attributes[ALTERNATIVE]))

    def kind(self, n):
        return StringAttr(self.alt[n]["op"]).value if n in self.alt else None

    def extra(self, n, key):
        return self.alt[n][key]

    def operand(self, n, role):
        """(the unit op, its operand index) of the vector operand role `role` of group `n`."""
        for o in self.members.get(n, []):
            for e in _entries(o, OPERAND):
                if e[0] == n and e[1] == role and len(e) == 3:
                    return o, e[2]
        raise NotRestorable(f"group {n} states no operand {role}")


def _cast(v, ty):
    """`v` as `ty` of the same bits."""
    return v if v.type == ty else arith.BitcastOp(ty, v).result


def _math(groups, n, mark_op):
    """The unit's own function of the vector pushed to it: what the pop or the unit op stands for."""
    unit, i = groups.operand(n, "x")
    fn = StringAttr(groups.extra(n, "function")).value
    x = unit.operands[i]
    if not _before(unit, mark_op):
        raise NotRestorable(f"group {n}: the push of {fn} is not in the block of its pop (a pipelined stream)")
    vt = VectorType(mark_op.results[0].type)
    f = _cast(x, VectorType.get(vt.shape, vt.element_type))
    return Operation.create(f"math.{fn}", results=[mark_op.results[0].type], operands=[f]).results[0]


def _before(a, b):
    """Whether `a` is in `b`'s block and comes before it."""
    if a.block != b.block:
        return False
    for o in a.block.operations:
        if o.operation == a:
            return True
        if o.operation == b:
            return False
    return False


def _extreme(groups, n, mark_op):
    name = StringAttr(groups.alt[n]["op"]).value
    ft = Type.parse(StringAttr(ArrayAttr(groups.alt[n]["results"])[0]).value)
    vt = VectorType(ft)
    lhs = _cast(mark_op.operands[0], ft)
    rhs = _cast(mark_op.operands[1], ft)
    got = Operation.create(name, results=[ft], operands=[lhs, rhs]).results[0]
    return _cast(got, mark_op.results[0].type)


def _lane_id(groups, n, mark_op):
    lanes = _int(groups.alt[n]["lanes"])
    return Operation.create("pytorchsim.lane_id", results=[mark_op.results[0].type], operands=[],
                            attributes={"lanes": IntegerAttr.get(IntegerType.get_signless(64), lanes)}).results[0]


HANDLERS = {"math": _math, "arith.minimumf": _extreme, "arith.maximumf": _extreme, "pytorchsim.lane_id": _lane_id}


def _handler(op_name):
    return HANDLERS.get(op_name) or HANDLERS.get(op_name.split(".")[0])


def run(module, **_):
    """Every marked result of every group replaced by its semantic value, the groups' unit ops erased, the
    attributes dropped; a group this host cannot restore is refused by name."""
    _refuse_unrunnable(module)
    misc_ops(module)
    groups = _Groups(module)
    if not groups.members:
        return
    for n in groups.members:
        if _kind_of(groups, n) not in HANDLED:
            raise NotRestorable(f"group {n}: no host restore of {groups.kind(n)} ({_kind_of(groups, n)})")
    order = _order(module)
    _dots(module, groups, order)
    _whole(module, groups, order)
    groups = _Groups(module)
    eups = _eup_groups(groups)
    if eups:
        for f in funcs(module):
            _follow(groups, eups, f.regions[0].blocks[0], {})
        groups = _Groups(module)
    marked = [(o, e) for n, ops in groups.members.items() for o in ops for e in _entries(o, RESULT) if e[0] == n
              and _kind_of(groups, n) not in PASS
              and _kind_of(groups, n) != "dot"
              and not (_kind_of(groups, n) == "math" and o.name in EUP)]
    done = set()
    for o, e in marked:
        n = e[0]
        if o in done:
            continue
        kind = groups.kind(n)
        h = _handler(kind or "")
        with InsertionPoint(o), o.location:
            got = h(groups, n, o)
        o.results[e[1]].replace_all_uses_with(got)
        done.add(o)
    _erase_units(module, groups)
    dce(module)
    for o in walk(module.operation):
        for a in ATTRS:
            if a in o.attributes:
                del o.attributes[a]


def _erase_units(module, groups):
    """The group's unit ops (and fences) no one reads, last first, then what only they read."""
    units = [o for n, ops in groups.members.items() for o in ops
             if o.name.startswith("pytorchsim_tpu.") or o.name == "pytorchsim.fusion_fence"]
    for o in reversed(units):
        if all(not any(True for _ in r.uses) for r in o.results):
            o.erase()
        else:
            raise NotRestorable(f"a unit op of a group is still read: {o}")


PASS = {"round_clamp_cast"}
"""The groups whose ops the host runs as they are (llvm.intr.lrint): only their attributes go."""

HANDLED = PASS | {"dot", "whole", "math", "arith.minimumf", "arith.maximumf", "lane_id"}


def _kind_of(groups, n):
    """The handler key of group `n`: its `kind` extra, else the semantic op's name."""
    if groups.kind(n) in WHOLE:
        return "whole"
    try:
        kind = StringAttr(groups.alt[n]["kind"]).value
    except (KeyError, ValueError):
        kind = groups.kind(n)
    return "math" if kind.startswith("math.") else kind


# The bf16 pack and unpack of the misc unit (examples/tpu/misc.hpp), which no group states: the shuffles and bitcasts
# they are.

def _const(ty, values):
    return arith.ConstantOp(ty, Attribute.parse(f"dense<{list(values)}> : {ty}")).result


def _shuffle(v, mask, n=None):
    elem = VectorType(v.type).element_type
    return Operation.create("vector.shuffle", results=[VectorType.get([n or len(mask)], elem)], operands=[v, v],
                            attributes={"mask": DenseI64ArrayAttr.get(list(mask))}).results[0]


def _vl_of(op):
    from ...passes.utils.ir_utils import const_int
    if op.name.endswith("misc.pack") and len(op.operands) == 2:
        return VectorType(op.results[0].type).shape[0]
    got = const_int(op.operands[-1])
    if got is None:
        raise NotRestorable(f"a misc unit op with a vl that is no constant: {op}")
    return got


def _word_vec(n):
    return VectorType.get([n], IntegerType.get_signless(32))


def _pack(op):
    h, w = _vl_of(op), VectorType(op.results[0].type).shape[0]
    i32 = IntegerType.get_signless(32)
    both = Operation.create("vector.shuffle", results=[_word_vec(2 * h)], operands=[_shuffle(op.operands[0], range(h)),
                            _shuffle(op.operands[1], range(h))],
                            attributes={"mask": DenseI64ArrayAttr.get(list(range(2 * h)))}).results[0]
    bits = []
    for part in (0, 1):
        u = _shuffle(both, range(part, 2 * h, 2))
        t = _word_vec(h)
        high = arith.ShRUIOp(u, _const(t, [16] * h)).result
        lsb = arith.AndIOp(high, _const(t, [1] * h)).result
        rne = arith.ShRUIOp(arith.AddIOp(arith.AddIOp(u, _const(t, [0x7FFF] * h)).result, lsb).result,
                            _const(t, [16] * h)).result
        nan = arith.CmpFOp(14, arith.BitcastOp(VectorType.get([h], F32Type.get()), u).result,
                           arith.BitcastOp(VectorType.get([h], F32Type.get()), u).result).result
        got = arith.SelectOp(nan, arith.OrIOp(high, _const(t, [0x40] * h)).result, rne).result
        bits.append(got)
    t = _word_vec(h)
    word = arith.OrIOp(bits[0], arith.ShLIOp(bits[1], _const(t, [16] * h)).result).result
    return word if w == h else _shuffle(word, list(range(h)) + [0] * (w - h))


def _unpack(op, upper):
    h, w = _vl_of(op), VectorType(op.results[0].type).shape[0]
    first = h if upper else 0
    words = _shuffle(op.operands[0], [(first + i) // 2 for i in range(h)])
    t = _word_vec(h)
    shift = _const(t, [16 * (1 - ((first + i) & 1)) for i in range(h)])
    got = arith.AndIOp(arith.ShLIOp(words, shift).result, _const(t, [-65536] * h)).result
    return got if w == h else _shuffle(got, list(range(h)) + [0] * (w - h))


def misc_ops(module):
    """Each misc.pack, unpack_lo and unpack_hi as the vector ops it is."""
    for o in [x for x in walk(module.operation)
              if x.name in ("pytorchsim_tpu.misc.pack", "pytorchsim_tpu.misc.unpack_lo",
                            "pytorchsim_tpu.misc.unpack_hi")]:
        with InsertionPoint(o), o.location:
            got = (_pack(o) if o.name.endswith("pack") and "unpack" not in o.name
                   else _unpack(o, o.name.endswith("hi")))
        o.results[0].replace_all_uses_with(got)
        o.erase()


# The EUP's queue: a pop stands for f(x) of the value pushed before it (in program order, however many trips back the
# pipeliner put the push), so the queue is followed at compile time. A loop that holds pushes and pops with the queue
# not empty on entry carries its D values through D more iter_args: the pushed f(x) joins at the tail, a pop takes
# the head.

EUP = ("pytorchsim_tpu.eup.push", "pytorchsim_tpu.eup.pop")


def _eup_groups(groups):
    return {n for n in groups.alt if _kind_of(groups, n) == "math"}


def _push_value(groups, op):
    n = _int(op.attributes[GROUP])
    fn = StringAttr(groups.extra(n, "function")).value
    i = next(e[2] for e in _entries(op, OPERAND) if e[0] == n and e[1] == "x")
    x = op.operands[i]
    vt = VectorType(x.type)
    ft = VectorType.get(vt.shape, F32Type.get()) if str(vt.element_type) == "i32" else vt
    with InsertionPoint(op), op.location:
        f = _cast(x, ft)
        return Operation.create(f"math.{fn}", results=[ft], operands=[f]).results[0]


def _holds(op, eups):
    return any(o.name in EUP and _int(o.attributes[GROUP]) in eups for o in walk(op))


def _follow(groups, eups, block, queues):
    """The queue of each group followed through `block`'s ops, in order."""
    for o in [x.operation for x in block.operations]:
        if o.name in EUP and GROUP in o.attributes and _int(o.attributes[GROUP]) in eups:
            n = _int(o.attributes[GROUP])
            if o.name.endswith("push"):
                queues.setdefault(n, []).append(_push_value(groups, o))
            else:
                if not queues.get(n):
                    raise NotRestorable(f"group {n}: a pop with nothing pushed before it")
                got = queues[n].pop(0)
                res = o.results[0]
                res_ty = res.type
                with InsertionPoint(o), o.location:
                    back = _cast(got, res_ty)
                res.replace_all_uses_with(back)
        elif o.regions and len(o.regions[0].blocks) and _holds(o, eups):
            if o.name == "scf.if":
                _follow_if(groups, eups, o, queues)
            elif o.name in ("affine.for", "scf.for"):
                _follow_loop(groups, eups, o, queues)
            else:
                raise NotRestorable(f"an EUP group inside {o.name}")


def _follow_loop(groups, eups, loop, queues):
    carried = [(n, list(q)) for n, q in sorted(queues.items()) if q and _holds_group(loop, n)]
    extra = [v for _, q in carried for v in q]
    if extra:
        loop = _rebuild(loop, extra)
    body = loop.regions[0].blocks[0]
    first = len(body.arguments) - len(extra)
    inner, at = {}, first
    for n, q in carried:
        inner[n] = list(body.arguments)[at:at + len(q)]
        at += len(q)
    _follow(groups, eups, body, inner)
    term = [x.operation for x in body.operations][-1]
    new_tail, outs, pos = [], {}, len(loop.results) - len(extra)
    for n, q in carried:
        if len(inner[n]) != len(q):
            raise NotRestorable(f"group {n}: a loop that leaves its queue {len(inner[n])} deep, not {len(q)}")
        new_tail += inner[n]
        outs[n] = list(loop.results)[pos:pos + len(q)]
        pos += len(q)
    for i, v in enumerate(new_tail):
        term.operands[len(term.operands) - len(extra) + i] = v
    for n in list(queues):
        if n in outs:
            queues[n] = outs[n]
    for n, q in inner.items():
        if n not in outs:
            pass


def _follow_if(groups, eups, op, queues):
    """Each arm followed from the queue the if is entered with; what an arm leaves in a queue and the other arm
    leaves otherwise (or not at all) is carried as results of the if, a queue left alike costs nothing."""
    held = [n for n in sorted(eups) if _holds_group(op, n)]
    arms = []
    for reg in op.regions:
        left = {n: list(queues.get(n, [])) for n in held}
        if len(reg.blocks):
            _follow(groups, eups, reg.blocks[0], left)
        arms.append(left)
    if len(arms) == 1:
        arms.append({n: list(queues.get(n, [])) for n in held})
    for n in held:
        if len(arms[0][n]) != len(arms[1][n]):
            raise NotRestorable(f"group {n}: the arms of an if leave its queue {len(arms[0][n])} and {len(arms[1][n])} deep")
    carried = [(n, k) for n in held for k in range(len(arms[0][n])) if arms[0][n][k] != arms[1][n][k]]
    new = _rebuild_if(op, [[arm[n][k] for n, k in carried] for arm in arms]) if carried else None
    for n in held:
        queues[n] = [new.results[len(op.results) + carried.index((n, k))] if (n, k) in carried else arms[0][n][k]
                     for k in range(len(arms[0][n]))]
    if new is not None:
        for a, b in zip(op.results, new.results):
            a.replace_all_uses_with(b)
        op.erase()


def _rebuild_if(op, extra):
    """`op` (scf.if) again with results for the values `extra[arm]` each arm yields after its own; the new op."""
    from ...passes.utils.ir_utils import clone_ops
    with InsertionPoint(op), op.location:
        new = Operation.create("scf.if", results=[r.type for r in op.results] + [v.type for v in extra[0]],
                               operands=list(op.operands), regions=2)
    for reg, tail, out in zip(list(op.regions) + [None] * 2, extra, new.regions):
        blk = out.blocks.append()
        ops, mapping = [], {}
        if reg is not None and len(reg.blocks):
            ops = [x.operation for x in reg.blocks[0].operations]
            clone_ops(ops[:-1] if ops[-1].name == "scf.yield" else ops, mapping, InsertionPoint(blk))
        yielded = [mapping.get(v, v) for v in ops[-1].operands] if ops and ops[-1].name == "scf.yield" else []
        with InsertionPoint(blk), op.location:
            Operation.create("scf.yield", results=[], operands=yielded + [mapping.get(v, v) for v in tail])
    return new


def _holds_group(op, n):
    return any(o.name in EUP and _int(o.attributes[GROUP]) == n for o in walk(op))


def _rebuild(loop, extra):
    """`loop` (affine.for) again with `extra` more iter_args, their initial values `extra`; its yield gets them
    yielded as they are, for the caller to set."""
    old = loop.regions[0].blocks[0]
    old_args = list(old.arguments)
    n_old_res = len(loop.results)
    attrs = {loop.attributes[i].name: loop.attributes[i].attr for i in range(len(loop.attributes))}
    if "operandSegmentSizes" in attrs:
        sizes = list(DenseI32ArrayAttr(attrs["operandSegmentSizes"]))
        sizes[-1] += len(extra)
        attrs["operandSegmentSizes"] = DenseI32ArrayAttr.get(sizes)
    with InsertionPoint(loop), loop.location:
        new = Operation.create(
            loop.name, results=[r.type for r in loop.results] + [v.type for v in extra],
            operands=list(loop.operands) + list(extra),
            attributes=attrs, regions=1)
    blk = new.regions[0].blocks.append(*([a.type for a in old_args] + [v.type for v in extra]))
    mapping = dict(zip(old_args, list(blk.arguments)))
    ops = [x.operation for x in old.operations]
    from ...passes.utils.ir_utils import clone_ops
    clone_ops(ops[:-1], mapping, InsertionPoint(blk))
    yielded = [mapping.get(v, v) for v in ops[-1].operands]
    with InsertionPoint(blk):
        Operation.create(ops[-1].name, results=[], operands=yielded + list(blk.arguments)[len(old_args):])
    for a, b in zip(loop.results, list(new.results)[:n_old_res]):
        a.replace_all_uses_with(b)
    loop.erase()
    return new


# A dot: the product of each of its tiles is computed whole at the group's anchor into a buffer P of the shape of the
# tile C, and each pop that ends a C tile's K sum is the vector of P at the place its mark states (the N tile, the
# input block and the row); the pops before it and a second array's are zeros.


def _order(module):
    return {o: i for i, o in enumerate(walk(module.operation))}


def _ancestor_blocks(op):
    out = []
    while op is not None:
        out.append(op.block) if op.parent is not None else None
        op = getattr(op.parent, "operation", op.parent)
    return out


def _available(v, at, order):
    from mlir.ir import BlockArgument
    blocks = _ancestor_blocks(at)
    if isinstance(v, BlockArgument):
        return any(v.owner == b for b in blocks)
    d = v.owner
    d = getattr(d, "operation", d)
    return order[d] < order[at] and any(d.block == b for b in blocks)


def _bring(v, at, order):
    """`v` as a value defined before `at`: itself, or its pure producer chain cloned at the insertion point."""
    if _available(v, at, order):
        return v
    d = getattr(v.owner, "operation", v.owner)
    if d.regions and len(d.regions[0].blocks) or d.name in ("memref.load", "affine.load"):
        raise NotRestorable(f"a value a pop's position needs is made by an op that cannot move: {d}")
    c = d.clone()
    for i, x in enumerate(list(c.operands)):
        c.operands[i] = _bring(x, at, order)
    order[c] = order[at] - 0.5
    return c.results[list(d.results).index(v)]


def _own(v):
    d = getattr(v, "owner", None)
    return getattr(d, "operation", d)


def _root(v):
    """The buffer `v` is a view of: the value under the view ops (alloc, get_global or an argument)."""
    while True:
        d = getattr(getattr(v, "owner", None), "operation", getattr(v, "owner", None))
        if d is None or getattr(d, "name", None) not in VIEWS or not len(d.operands):
            return v
        v = d.operands[0]


VIEWS = ("memref.reinterpret_cast", "memref.subview", "memref.collapse_shape", "memref.expand_shape", "memref.cast",
         "memref.reshape", "pytorchsim.bank_view", "pytorchsim_tpu.vpu.packed_view")


def _rk(v):
    """What names the buffer `v` is a view of, the same for every wrapper of it."""
    r = _root(v)
    d = getattr(r, "owner", None)
    return getattr(d, "operation", d) if d is not None else str(r)


def _reroot(v, root, new, at, order):
    """The views of `new` that `v` is of `root`, cloned at the insertion point."""
    if _own(v) == _own(root):
        return new
    d = getattr(v.owner, "operation", v.owner)
    c = d.clone()
    for i, x in enumerate(list(c.operands)):
        if i == 0 and _rk(x) == _rk(root):
            c.operands[i] = _reroot(x, root, new, at, order)
        else:
            c.operands[i] = _bring(x, at, order)
    return c.results[0]


def _dots(module, groups, order):
    from mlir.ir import ArrayAttr as A
    roles = _roles(module)
    bigs = {}
    for n in [n for n in groups.alt if _kind_of(groups, n) == "dot"]:
        alt = groups.alt[n]
        dots = list(A(alt["dots"]))
        anchors = sorted([o for o in groups.members[n] if ALTERNATIVE in o.attributes], key=lambda o: order[o])
        pops = [(o, e) for o in groups.members[n] for e in _entries(o, RESULT) if e[0] == n]

        def role(anchor, name):
            return _role(roles, order, n, name, anchor)
        for anchor in anchors:
            for j, d in enumerate(dots):
                a, b, c = role(anchor, f"A{j}"), role(anchor, f"B{j}"), role(anchor, f"C{j}")
                root = _root(c)
                key = (n, j)
                if key not in bigs:
                    f = anchor
                    while f.name != "func.func":
                        f = getattr(f.parent, "operation", f.parent)
                    with InsertionPoint.at_block_begin(f.regions[0].blocks[0]), anchor.location:
                        bigs[key] = (memref.AllocOp(root.type, [], []).result, root)
                big = bigs[key][0]
                with InsertionPoint(anchor), anchor.location:
                    pv = _reroot(c, root, big, anchor, order)
                    maps = DictAttr(d)["attrs"]
                    Operation.create("pytorchsim_host.dot", results=[], operands=[a, b, pv],
                                     attributes={"indexing_maps": DictAttr(maps)["indexing_maps"]})
        for pop, e in pops:
            res = pop.results[0]
            if not any(True for _ in res.uses):
                continue
            ex = DictAttr(e[2])
            big, root = bigs[(n, e[1])]
            vt = VectorType(res.type)
            with InsertionPoint(pop), pop.location:
                if not BoolAttr(ex["last"]).value or BoolAttr(ex["second"]).value:
                    got = arith.ConstantOp(res.type, Attribute.parse(f"dense<0> : {vt}")).result
                else:
                    got = _product(roles, order, n, e[1], ex, pop, big)
            res.replace_all_uses_with(got)


def _carried(n, role, pop):
    """The index group `n` states as `role` for `pop`: what the stamped op that reads the pop's result puts into it."""
    from ...passes.utils.ir_utils import producer
    for u in pop.results[0].uses:
        c = getattr(u.owner, "operation", u.owner)
        if c.name == "vector.insert" and GROUP in c.attributes and any(e[0] == n and e[1] == role for e in _entries(c, OPERAND)):
            return producer(c.operands[0]).operands[0]
    raise NotRestorable(f"group {n}: no {role} stated for {pop}")


def _product(roles, order, n, j, ex, pop, big):
    """The rows of P `pop` stands for: at its place in C's view (the stated N tile, input block and row)."""
    from mlir.ir import MemRefType
    from ...passes.utils.ir_utils import const_index, transfer_read, zero_of
    view = _role(roles, order, n, f"V{j}", pop)
    pview = _reroot(view, _root(view), big, pop, order)
    if MemRefType(pview.type).rank != 2:
        raise NotRestorable(f"group {n}: a pop's view of C is not [lane, depth]: {pview.type}")

    def at(role):
        return const_index(_int(ex[role])) if role in ex else _bring(_carried(n, role, pop), pop, order)
    tile, m = at("tile"), at("m")
    if BoolAttr(ex["upper"]).value:
        tile = arith.AddIOp(tile, const_index(1)).result
    flat = arith.AddIOp(arith.AddIOp(arith.MulIOp(tile, const_index(_int(ex["extent"]))).result,
                                     arith.MulIOp(m, const_index(_int(ex["span"]))).result).result,
                        const_index(_int(ex["row"]))).result
    res = VectorType(pop.results[0].type)
    pe = MemRefType(big.type).element_type
    live = min(_int(ex["live"]), res.shape[0])
    got = transfer_read(VectorType.get([live], pe), pview, [const_index(0), flat], zero_of(pe), True)
    if live < res.shape[0]:
        fv = VectorType.get(res.shape, pe)
        zeros = arith.ConstantOp(fv, Attribute.parse(
            f"dense<0.0> : {fv}" if isinstance(pe, FloatType) else f"dense<0> : {fv}")).result
        got = Operation.create("vector.insert_strided_slice", results=[fv], operands=[got, zeros],
                               attributes={"offsets": ArrayAttr.get([IntegerAttr.get(IntegerType.get_signless(64), 0)]),
                                           "strides": ArrayAttr.get([IntegerAttr.get(IntegerType.get_signless(64), 1)])}).results[0]
    return _cast(got, pop.results[0].type)


def _stated(roles, order, n, role, at):
    """The index group `n` states as `role` for the op `at`: the operand of the fence of that role nearest to `at` in a
    block that holds it (after it for a pop's, before it where a scheduler hoisted the fence out of a loop)."""
    blocks = _ancestor_blocks(at)
    found = [o for o in roles.get((n, role), []) if o.block in blocks]
    if not found:
        raise NotRestorable(f"group {n}: no {role} stated for {at}")
    return min(found, key=lambda o: abs(order[o] - order[at])).operands[0]


_READS_ONLY = ("vector.transfer_read", "affine.vector_load", "vector.load", "memref.load", "affine.load")
LLVM_GLUE = ("llvm.intr.vector.insert", "llvm.intr.vector.extract", "llvm.mlir.poison")


def dce(module, keep=()):
    """The ops no one reads that only compute a value: the glue a group's unit ops leave behind."""
    from .lane_loops import _pure
    while True:
        dead = [o for o in reversed(walk(module.operation))
                if o.results and not any(any(True for _ in r.uses) for r in o.results)
                and o not in keep
                and not (o.regions and len(o.regions[0].blocks)) and (_pure(o) or o.name in _READS_ONLY or o.name in LLVM_GLUE)]
        if not dead:
            return
        for o in dead:
            o.erase()


# The cross-lane groups: a distributed reduction, a layout conversion and a gather, which the host does whole over
# the tiles (semantic_ops.py) where the group's first op stands; every op of the group goes.

WHOLE = {"pytorchsim.distributed_reduction": "reduction", "pytorchsim.convert_layout": "convert_layout",
         "pytorchsim.gather": "gather"}


def _roles(module):
    roles = {}
    for o in walk(module.operation):
        for e in _entries(o, OPERAND):
            if len(e) == 2:
                roles.setdefault((e[0], e[1]), []).append(o)
    return roles


def _role(roles, order, n, name, anchor):
    c = [o for o in roles.get((n, name), []) if order[o] < order[anchor]]
    if not c:
        raise NotRestorable(f"group {n}: no {name} before its anchor")
    o = max(c, key=lambda x: order[x])
    return o.operands[0] if o.name == "pytorchsim.fusion_fence" else o.results[0]


def _whole(module, groups, order):
    roles = _roles(module)
    for n in groups.alt:
        op = groups.kind(n)
        if op not in WHOLE or n not in groups.members:
            continue
        alt = groups.alt[n]
        attrs = DictAttr(alt["attrs"])
        anchors = sorted([o for o in groups.members[n] if ALTERNATIVE in o.attributes], key=lambda o: order[o])
        for anchor in anchors:
            with InsertionPoint(anchor), anchor.location:
                if op == "pytorchsim.distributed_reduction":
                    Operation.create("pytorchsim_host.reduction", results=[], operands=[
                        _role(roles, order, n, "src", anchor), _role(roles, order, n, "dst", anchor)],
                        attributes={"by": attrs["by"]})
                elif op == "pytorchsim.convert_layout":
                    Operation.create("pytorchsim_host.convert_layout", results=[], operands=[
                        _role(roles, order, n, "src", anchor), _role(roles, order, n, "dst", anchor)],
                        attributes={k: attrs[k] for k in ("src_perm", "dst_perm", "static_offsets", "static_sizes",
                                                         "static_strides", "added_dims", "into_window")
                                    if k in attrs})
                else:
                    k = len(ArrayAttr(alt["members"])) if "members" in alt else 1
                    ops = [_role(roles, order, n, "index", anchor)]
                    for i in range(k):
                        ops += [_role(roles, order, n, f"src{i}", anchor), _role(roles, order, n, f"dst{i}", anchor)]
                    Operation.create("pytorchsim_host.gather", results=[], operands=ops,
                                     attributes={"axis": attrs["axis"]})
        marks = [(o, e) for o in groups.members[n] for e in _entries(o, RESULT) if e[0] == n]
        if "pops_in_consumer" in alt and BoolAttr(alt["pops_in_consumer"]).value:
            _put_loads_back(roles, order, n, marks)
            gone = set()
        else:
            gone = _drop_readers(n, marks, groups.members[n])
        left = sorted([o for o in groups.members[n] if id(o) not in gone], key=lambda x: -order[x])
        for _ in range(12):
            keep_left = []
            for o in left:
                if any(any(True for _ in r.uses) for r in o.results):
                    keep_left.append(o)
                else:
                    o.erase()
            left = keep_left
            if not left:
                break
            dce(module, set(left))
        if left:
            raise NotRestorable(f"group {n}: an op of the group is read outside it: {left[0]}")


def _put_loads_back(roles, order, n, marks):
    """Each marked value, which a loop's load of the destination was replaced by, read from the destination again at
    the loop's induction variables."""
    for o, e in marks:
        ex = DictAttr(e[2])
        v = o.results[_int(ex["result"])]
        dst = _role(roles, order, n, f"dst{e[1]}", o)
        ivs = [_stated(roles, order, n, StringAttr(x).value, o) for x in ArrayAttr(ex["ivs"])]
        with InsertionPoint(o), o.location:
            load = Operation.create("affine.vector_load", results=[v.type], operands=[dst] + ivs,
                                    attributes={"map": AffineMapAttr.get(AffineMap.get_identity(len(ivs)))})
        v.replace_all_uses_with(load.results[0])


def _drop_readers(n, marks, members):
    """The ops that carry the marked results of group `n` to the group's own writes, erased with what only they
    read (a group's results go to no one else); the ids of the `members` among them."""
    seen, todo = [], [o.results[0] for o, _ in marks]
    while todo:
        for u in list(todo.pop().uses):
            c = getattr(u.owner, "operation", u.owner)
            if c in seen:
                continue
            if c.regions and len(c.regions[0].blocks):
                raise NotRestorable(f"group {n}: a result is read by {c.name}, which holds a region")
            if not (_glue(c) or (GROUP in c.attributes and _int(c.attributes[GROUP]) == n)):
                raise NotRestorable(f"group {n}: a result is read outside the group, by {c}")
            seen.append(c)
            todo += list(c.results)
    gone, ours = set(), set()
    while len(gone) < len(seen):
        step = [c for c in seen if id(c) not in gone and not any(any(True for _ in r.uses) for r in c.results)]
        if not step:
            raise NotRestorable(f"group {n}: a result is read in a cycle")
        for c in step:
            ours.update(id(m) for m in members if id(m) not in ours and m == c)
            c.erase()
            gone.add(id(c))
    return ours


def _glue(op):
    """Whether `op` only computes a value: pure, a unit op or a fence."""
    from .lane_loops import _pure
    return _pure(op) or op.name in LLVM_GLUE or op.name.startswith("pytorchsim_tpu.") \
        or op.name == "pytorchsim.fusion_fence"
