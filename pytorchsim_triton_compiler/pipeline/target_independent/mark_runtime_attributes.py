"""pytorchsim-mark-runtime-attributes: every TOG-side quantity whose backward slice reaches a
memory read is given a runtime attribute record: the value itself, recorded where the program reads it at the trips of
the loops around the read (a branch's condition outside every loop as itself), or it is refused by name."""
import hashlib
import json
import math
from collections import namedtuple

from ...contract.stop import Reason, Refused
from ...dialect.pytorchsim import (
    TransferOp, branch_controls, effects_on, is_loop, loop_like, moved_shape, ops_named, region_inputs,
    terminator_controls)
from ...dialect.togsim import RuntimeAttributeIndexOp, RuntimeAttributeValueOp
from ...support.buffer_users import buffer_root, buffer_users
from ...support.ir_utils import const_int, funcs, is_memref, next_op, walk
from ...support.passes import pass_name
from ...support.scratchpad_arguments import held_argument

NAME = pass_name(__name__)

VALUE, INDEX = RuntimeAttributeValueOp.OPERATION_NAME, RuntimeAttributeIndexOp.OPERATION_NAME
RECORDS = (VALUE, INDEX)
PLUMBING = "togsim.runtime_attribute_plumbing"
"""Stamped on every op this pass makes besides the records: what feeds a record alone, which the TOG
does not compute node and the ELF and the sample erase with the records."""

TILE_CONTROL = "togsim.tile_control"
"""Stamped by a target's lowering on a loop or a branch it makes that holds no DMA and that the tile itself decides:
part of the tile's compute, not one the TOG replays by a record."""

MAX_RANK = 8

SOURCES = "togsim.runtime_attribute_sources"
"""Stamped on every record: the function arguments its value is read from, by argument number -- what a
run must hold as the launch did for its records to be the launch's."""

RECORD_ID = "runtime_attribute"
"""A gather transfer's own attribute: the id of the index record its indices are snapshotted in."""

UNRECORDED = "togsim.runtime_attribute_unrecorded"
"""Stamped on a gather whose record has no static capacity, or a read in a loop whose trips cannot be counted, with the
refusal: the ELF runs without it, and the TOG, which would read it, is refused there."""

TABLE_STAMP = "togsim.runtime_attribute_table"
"""On the module, once marked: the attribute table of its records, as JSON ({"table_hash", "attributes"}), which
the lowering of the records and the TOG build find again in the records they read."""

Sink = namedtuple("Sink", "op value kind")


def refuse(message):
    """The kernel stops at the target-specific step for a value no runtime attribute can state."""
    return Refused(Reason.RUNTIME_ATTRIBUTE, "runtime attribute: " + message)


class NoRecord(Refused):
    """A record no static capacity bounds or no trip indexes: what the TOG cannot read, while the ELF needs none."""

    def __init__(self, message):
        super().__init__(Reason.RUNTIME_ATTRIBUTE, "runtime attribute: " + message)


def refuse_unrecorded(module):
    """The refusal of the first gather or read of `module` left unrecorded (NoRecord)."""
    import mlir.ir as ir
    for o in ops_named(module, f"*[{UNRECORDED}]"):
        raise refuse(ir.StringAttr(o.attributes[UNRECORDED]).value.removeprefix("runtime attribute: "))


def run(module, **_):
    """Mark every function of `module`: one record per read point, ids 0, 1, ... in program order, and
    the table of them stamped on the module (TABLE_STAMP)."""
    import mlir.ir as ir
    for f in funcs(module):
        _Marker(f.operation).mark()
    recs = records(module)
    if recs:
        table = attribute_table(recs)
        module.operation.attributes[TABLE_STAMP] = ir.StringAttr.get(table_text([table[k] for k in sorted(table)]))


def records(module):
    """Every runtime attribute record of `module`, in program order."""
    return ops_named(module, *RECORDS)


def erase_records(module):
    """The module as if this pass had not run: every record erased, a value's by the value, then
    every op it made for them that no other op came to read, and every stamp it left but theirs."""
    if TABLE_STAMP in module.operation.attributes:
        del module.operation.attributes[TABLE_STAMP]
    for name in (UNRECORDED, RECORD_ID):
        for o in ops_named(module, f"*[{name}]"):
            del o.attributes[name]
    for o in records(module):
        if len(o.results):
            o.results[0].replace_all_uses_with(o.operands[0])
        o.erase()
    for o in reversed(ops_named(module, f"*[{PLUMBING}]")):
        if not any(list(r.uses) for r in o.results):
            o.erase()


TABLE_FIELDS = ("rank", "capacity", "fill", "elem_bits", "sources")


def table_text(attributes):
    """The JSON a module states its table in: `attributes` and their hash."""
    return json.dumps({"table_hash": table_hash(attributes), "attributes": attributes})


def verify_table(module, attributes, who):
    """`attributes`, the table `who` reads off the records of `module`, against the table the marking
    stamped: a RuntimeError naming the first field that differs."""
    import mlir.ir as ir
    if TABLE_STAMP not in module.operation.attributes:
        raise RuntimeError(f"{who}: the module has records and no {TABLE_STAMP}, which {NAME} leaves")
    stamped = json.loads(ir.StringAttr(module.operation.attributes[TABLE_STAMP]).value)["attributes"]
    if len(stamped) != len(attributes):
        raise RuntimeError(f"{who}: the records state {len(attributes)} attributes, {NAME} stamped {len(stamped)}")
    for want, got in zip(stamped, attributes):
        for field in ("id",) + TABLE_FIELDS:
            if want[field] != got[field]:
                raise RuntimeError(f"{who}: runtime attribute {want['id']} has {field} {got[field]}, "
                                   f"{NAME} stamped {want[field]}")


def table_hash(attributes):
    """The u64 a record file's header and the manifest both state for `attributes`."""
    text = json.dumps(attributes, sort_keys=True).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little")


def attribute_table(recs):
    """{id: attribute} of every record id: its rank, capacity, trip dims (`fill`, an index record's),
    element width and the function arguments it is read from."""
    import mlir.ir as ir
    by_id = {}
    for o in recs:
        i = ir.IntegerAttr(o.attributes["id"]).value
        got = by_id.setdefault(i, {"id": i, "rank": ir.IntegerAttr(o.attributes["rank"]).value,
                                   "capacity": [], "fill": None, "elem_bits": 64, "sources": []})
        if SOURCES not in o.attributes:
            raise RuntimeError(f"runtime attribute {i} has a record that states no {SOURCES}")
        got["sources"] = sorted(set(got["sources"]) | set(ir.DenseI64ArrayAttr(o.attributes[SOURCES])))
        if o.name == INDEX:
            got["capacity"] = list(ir.DenseI64ArrayAttr(o.attributes["capacity"]))
            got["fill"] = len(list(o.opview.extents))
            got["elem_bits"] = ir.IntegerType(ir.MemRefType(o.opview.source.type).element_type).width
    if sorted(by_id) != list(range(len(by_id))):
        raise RuntimeError(f"runtime attribute ids {sorted(by_id)} are not 0..{len(by_id) - 1}")
    return by_id


def gather_pairs(module):
    """{gather transfer: index record} of `module`: each gather that states the id of its record with the record of
    that id last written before it -- the trips of an unrolled loop each write the one id, their gather after it, so
    the two effects on the record (written, then read) keep the pairs. A RuntimeError where none stands before a
    gather, in its block or one around it."""
    import mlir.ir as ir
    from ...dialect.pytorchsim import TRANSFER_OPS
    out, last = {}, {}
    for o in walk(module.operation):
        if o.name == INDEX:
            last[ir.IntegerAttr(o.attributes["id"]).value] = o
        elif o.name in TRANSFER_OPS and RECORD_ID in o.attributes:
            i = ir.IntegerAttr(o.attributes[RECORD_ID]).value
            if i not in last or not _in_or_under(o, last[i].block):
                raise RuntimeError(f"a gather reads runtime attribute {i}, which no record before it writes: {o}")
            out[o] = last[i]
    return out


def _in_or_under(op, block):
    """Whether `op` stands in `block` or in a region of an op of it."""
    while op is not None:
        if op.block == block:
            return True
        op = _parent_op(op)
        if op is None or op.name == "func.func":
            return False
    return False


def _same(a, b):
    return getattr(a, "operation", a) == getattr(b, "operation", b)


def _in(x, xs):
    return any(_same(x, y) for y in xs)


def _parent_op(op):
    p = op.parent
    return None if p is None else p.operation


def rests_on_data(value, func):
    """Whether `value`, of function `func`, rests on a memory read: what the TOG has only as a record."""
    return bool(_Marker(func).reads_of(value))


def _short(op):
    return " ".join(str(getattr(op, "operation", op)).split("\n")[0].split())[:120]


class _Marker:
    """The analysis of one function: its sinks, the reads they rest on, and the records they take."""

    def __init__(self, func):
        import mlir.ir as ir
        self.ir = ir
        self.func = func
        self._ops = None

    @property
    def ops(self):
        """Every op of the function, in program order."""
        if self._ops is None:
            self._ops = walk(self.func)
        return self._ops

    def at(self, op):
        """`op`'s place in program order: the key it is known by here."""
        return next(k for k, o in enumerate(self.ops) if _same(o, op))

    def loops_of(self, op):
        """The loops enclosing `op` inside the function, outermost first; no record is indexed by the
        trips of a loop with no iv, or with one that starts at no one value."""
        out, p = [], _parent_op(op)
        while p is not None and not _same(p, self.func):
            loop = loop_like(p)
            if loop is not None and len(loop.ivs) == len(loop.lbs) == len(loop.steps):
                out.append(p)
            elif is_loop(p):
                raise NoRecord(f"attribute of {_short(op)} has no trip to be indexed by in {_short(p)}, "
                               f"a loop with no iv or none that starts at one value")
            p = _parent_op(p)
        return out[::-1]

    def sinks(self):
        """Every value the TOG states or runs by: a transfer's address, bounds and offset stride, a
        loop's bounds and step, a branch's controls."""
        out = []
        for o in self.ops:
            if o.name == TransferOp.OPERATION_NAME:
                tx = o.opview
                vals = [tx.dram_offset] + list(tx.bounds)
                if tx.dyn_offset_stride is not None:
                    vals.append(tx.dyn_offset_stride)
                out += [Sink(o, v, "transfer") for v in vals]
                continue
            loop = loop_like(o)
            if loop is not None:
                for kind, bounds in (("bound", loop.lbs + loop.ubs), ("step", loop.steps)):
                    out += [Sink(o, b, kind) for b in bounds if not isinstance(b, int)]
                continue
            out += [Sink(o, c, "branch") for c in branch_controls(o) or ()]
            p = _parent_op(o)
            if p is not None and is_loop(p):
                out += [Sink(p, c, "branch") for c in terminator_controls(o) or ()]
        return out

    @staticmethod
    def is_read(op):
        """Whether `op` reads memory: a read (or effects it does not state) on a memref operand."""
        return any(is_memref(v) and effects_on(op, v) & {"read", "unknown"} for v in op.operands)

    def reads_of(self, value, seen=None):
        """The read points `value` rests on, walking its operands back: through a loop's iter_args to
        their inits and yields, ending at a loop iv, a function argument, a read or an integer made of a vector that
        rests on one; a reduction's combiner argument rests on the reduction's operands; any other block argument is
        refused."""
        seen = [] if seen is None else seen
        if any(x == value for x in seen):
            return []
        seen.append(value)
        if isinstance(value, self.ir.BlockArgument):
            owner = value.owner.owner
            if owner is None or _same(owner, self.func):
                return []
            loop = loop_like(owner)
            for arg, init, yielded in (loop.iter_args if loop is not None else ()):
                if arg == value:
                    return self.reads_of(init, seen) + (
                        self.reads_of(yielded, seen) if yielded is not None else [])
            if loop is not None and any(iv == value for iv in loop.ivs):
                return []
            inputs = region_inputs(value)
            if inputs is None and owner.name == "pytorchsim.reduction":
                inputs = list(owner.operands)
            if loop is None and inputs is not None:
                return [r for v in inputs for r in self.reads_of(v, seen)]
            raise refuse(f"a TOG-side value rests on a block argument of {_short(owner)} that is no "
                         f"loop iv or iter_arg")
        op = value.owner.operation
        if self.is_read(op) or self.is_made_of_a_vector(op):
            return [op]
        loop = loop_like(op)
        if loop is not None:
            _, init, yielded = loop.iter_args[list(op.results).index(value)]
            return self.reads_of(init, seen) + (self.reads_of(yielded, seen) if yielded is not None else [])
        inputs = region_inputs(value)
        if inputs is None:
            k = list(op.results).index(value)
            terminators = [list(block.operations)[-1].operation for region in op.regions for block in region.blocks]
            inputs = list(op.operands) + [t.operands[k] for t in terminators if k < len(t.operands)]
        else:
            inputs += branch_controls(op) or []
        return [r for v in inputs if not is_memref(v) for r in self.reads_of(v, seen)]

    def is_made_of_a_vector(self, op):
        """Whether `op` makes one integer of a vector that rests on a read: no record holds the vector."""
        ir = self.ir
        return (len(op.results) == 1 and isinstance(op.results[0].type, (ir.IntegerType, ir.IndexType))
                and branch_controls(op) is None and not is_loop(op)
                and any(isinstance(v.type, ir.VectorType) and self.reads_of(v) for v in op.operands))

    def mark(self):
        """Record every sink resting on a read -- a branch's condition outside every loop as itself, any
        other at the read points it rests on, unless one of them stands in a loop with no iv -- each record stamped
        with the SOURCES its value is read from."""
        reached, conditions = [], []
        for s in self.sinks():
            got = self.reads_of(s.value)
            if not got:
                continue
            if s.kind == "branch" and self.outside_loops(s.value) and not _in(s.value.owner, got):
                conditions += [] if any(c == s.value for c in conditions) else [s.value]
                continue
            if any(self.planned(r, lambda r=r: self.loops_of(r)) is False for r in got):
                continue
            reached += [r for r in got if not _in(r, reached)]
        gathers = [o for o in self.ops if o.name == TransferOp.OPERATION_NAME and o.opview.gather_indices is not None]
        plans = [(self.at(r), r, self.result_of(r), None) for r in reached]
        plans += [(self.at(c.owner), c.owner.operation, c, None) for c in conditions]
        plans += [(self.at(g), g, None, self.planned(g, lambda g=g: self.snapshot_of(g))) for g in gathers]
        plans = [p for p in sorted(plans, key=lambda p: p[0]) if p[3] is not False]
        for i, (_, op, value, plan) in enumerate(plans):
            seen = []
            if value is None:
                src = self.buffer_sources(op.opview.gather_indices, seen)
                rec = self.record_snapshot(op, plan, i)
            else:
                src = self.read_sources(op, seen)
                rec = self.record_value(op, value, i)
            rec.attributes[SOURCES] = self.ir.DenseI64ArrayAttr.get(sorted(src))

    def outside_loops(self, value):
        """Whether `value` is an op's result with no loop around that op inside the function."""
        if isinstance(value, self.ir.BlockArgument):
            return False
        p = _parent_op(value.owner.operation)
        while p is not None and not _same(p, self.func):
            if is_loop(p):
                return False
            p = _parent_op(p)
        return True

    def value_sources(self, value, seen):
        """The function arguments `value` is read from: those of every read point it rests on."""
        out = set()
        for r in self.reads_of(value):
            out |= self.read_sources(r, seen)
        return out

    def read_sources(self, op, seen):
        """The function arguments what `op` reads comes from: its buffers' and its other operands'. `seen`: the ops and
        the buffers already followed, as a value may rest on itself a trip ago."""
        if _in(op, seen):
            return set()
        seen.append(op)
        out = set()
        for v in op.operands:
            out |= self.buffer_sources(v, seen) if is_memref(v) else self.value_sources(v, seen)
        return out

    def buffer_sources(self, mem, seen):
        """The function arguments the contents of `mem` come from: the argument it, or the slot or the scalar copy, is a
        view of, and what every op writing that buffer reads (a load its DRAM view and address)."""
        ir = self.ir
        root = buffer_root(mem)
        if _in(root, seen):
            return set()
        seen.append(root)
        of_func = isinstance(root, ir.BlockArgument) and _same(root.owner.owner, self.func)
        held = root.arg_number if of_func else held_argument(self.func, mem)
        out = set() if held is None else {held}
        for u in buffer_users(mem):
            if u.writes:
                out |= self.read_sources(u.op, seen)
        return out

    def planned(self, op, plan):
        """`plan()`, or False with `op` stamped UNRECORDED when it raises NoRecord."""
        try:
            return plan()
        except NoRecord as e:
            op.attributes[UNRECORDED] = self.ir.StringAttr.get(str(e))
            return False

    def snapshot_of(self, op):
        """(loops, row shape, capacity) of the index snapshot an indirect transfer takes: a row of its
        index tile's leading entries per trip of every loop around it -- one per position on the gather
        axis, or for a gather with none the whole data tile, 0 where masked -- refused where that is no fixed array."""
        loops = self.loops_of(op)
        p = _parent_op(op)
        while loops and p is not None and not _same(p, loops[0]):
            if branch_controls(p) is not None:
                raise refuse(f"the indirect transfer {_short(op)} sits under {_short(p)} inside "
                             f"{_short(loops[0])}")
            p = _parent_op(p)
        ty = self.ir.MemRefType(op.opview.gather_indices.type)
        tile = list(moved_shape(op))
        axis = op.opview.gather_dim
        shape = list(ty.shape)
        if axis is not None and sum(d != 1 for d in shape) <= 1 and math.prod(shape) >= tile[axis.value]:
            shape = [tile[axis.value]]
        elif axis is None and len(shape) == len(tile) and all(s >= t for s, t in zip(shape, tile)):
            shape = tile
        elif axis is None and [s for s in shape if s != 1] == [t for t in tile if t != 1]:
            shape = tile
        else:
            raise refuse(f"the index tile of {_short(op)} is no one entry per position of its gather")
        if axis is None and sum(d != 1 for d in tile) <= 1:
            shape = [math.prod(tile)]
        if len(loops) > 4 or len(loops) + len(shape) > MAX_RANK:
            raise refuse(f"the index snapshot of {_short(op)} would have rank {len(loops) + len(shape)}, "
                         f"more than {MAX_RANK} or {4} trip dims")
        caps = []
        for loop in loops:
            got = loop_like(loop)
            lb, ub, step = (b if isinstance(b, int) else const_int(b)
                            for b in (got.lbs[0], got.ubs[0], got.steps[0]))
            if step is None or step <= 0:
                raise refuse(f"the step of {_short(loop)} rests on a value that is no positive constant")
            if lb is None or ub is None:
                raise NoRecord(f"attribute of the index snapshot of {_short(op)} has no static capacity "
                               f"on dim {len(caps)}")
            caps.append(max(1, -(-(ub - lb) // step)))
        return loops, shape, caps

    def record_snapshot(self, op, plan, i):
        """G just before the indirect transfer, which takes its id: its index tile at the trips of the loops around it,
        with the transfer's bounds, which mask it."""
        from mlir.dialects import arith
        ir = self.ir
        loops, shape, caps = plan
        with ir.InsertionPoint(op), op.location:
            trips, extents = [], []
            for loop in loops:
                got = loop_like(loop)
                trips.append(self.trip(got.ivs[0], got.lbs[0], got.steps[0]))
                span = self.plumb(arith.SubIOp(self.index(got.ubs[0]), self.index(got.lbs[0])).result)
                step = self.index(got.steps[0])
                extents.append(self.plumb(arith.MaxSIOp(self.plumb(arith.CeilDivSIOp(span, step).result),
                                                        self.index(0)).result))
            bounds = list(op.opview.bounds)
            attrs = self.attrs(i, len(loops) + len(shape), capacity=caps + shape)
            op.attributes[RECORD_ID] = attrs["id"]
            attrs["operandSegmentSizes"] = ir.DenseI32ArrayAttr.get([1, len(trips), len(extents), len(bounds)])
            return ir.Operation.create(INDEX, results=[], attributes=attrs,
                                       operands=[op.opview.gather_indices] + trips + extents + bounds)

    def plumb(self, v):
        """`v`, the op that makes it stamped as what feeds a record alone."""
        v.owner.operation.attributes[PLUMBING] = self.ir.UnitAttr.get()
        return v

    def index(self, v):
        """The bound or step `v`, an integer value or an int, as an index."""
        from mlir.dialects import arith
        idx = self.ir.IndexType.get()
        c = v if isinstance(v, int) else const_int(v)
        if c is not None:
            return self.plumb(arith.ConstantOp(idx, self.ir.IntegerAttr.get(idx, c)).result)
        return v if isinstance(v.type, self.ir.IndexType) else self.plumb(arith.IndexCastOp(idx, v).result)

    def trip(self, iv, lb, step):
        """How many steps the loop counter `iv` is past `lb`."""
        from mlir.dialects import arith
        t = self.plumb(arith.SubIOp(self.index(iv), self.index(lb)).result)
        one = (step if isinstance(step, int) else const_int(step)) == 1
        return t if one else self.plumb(arith.DivSIOp(t, self.index(step)).result)

    def record_value(self, op, value, i):
        """The record of `value` right behind `op`, which reads it, at the trips of the loops around it; every other use
        takes what the record yields."""
        ir = self.ir
        around = [b for loop in map(loop_like, self.loops_of(op)) for b in zip(loop.ivs, loop.lbs, loop.steps)]
        if len(around) > MAX_RANK:
            raise refuse(f"the record of {_short(op)} would have rank {len(around)}, above {MAX_RANK}")
        with ir.InsertionPoint(next_op(op)), op.location:
            trips = [self.trip(*b) for b in around]
            rec = ir.Operation.create(VALUE, results=[value.type], operands=[value] + trips,
                                      attributes=self.attrs(i, len(trips)))
        for use in list(value.uses):
            owner = getattr(use.owner, "operation", use.owner)
            if not _same(owner, rec):
                owner.operands[use.operand_number] = rec.results[0]
        return rec

    def result_of(self, op):
        """The scalar integer `op` reads, or a refusal naming why no record holds it."""
        ir = self.ir
        if len(op.results) != 1:
            raise refuse(f"{_short(op)} reaches the TOG and reads no single value")
        v = op.results[0]
        if isinstance(v.type, (ir.IntegerType, ir.IndexType)):
            return v
        if isinstance(v.type, ir.FloatType):
            raise refuse(f"a TOG-side value rests on the float value {_short(op)}")
        raise refuse(f"a TOG-side value rests on the vector value {_short(op)}, which no record can hold")

    def attrs(self, i, rank, **arrays):
        ir = self.ir
        i32 = ir.IntegerType.get_signless(32)
        out = {"id": ir.IntegerAttr.get(i32, i), "rank": ir.IntegerAttr.get(i32, rank)}
        out.update({k: ir.DenseI64ArrayAttr.get(list(v)) for k, v in arrays.items()})
        return out
