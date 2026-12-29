"""pytorchsim-mark-runtime-attributes: every TOG-side quantity whose backward slice reaches a
memory read is given a runtime attribute record -- a scalar at a read outside every loop (a branch's condition
there a scalar as itself), an array before the loop nest with an element at a read inside one -- or is refused by name."""
import hashlib
import json
import math
from collections import namedtuple

from ...contract.stop import Reason, Refused
from ...dialect.pytorchsim import (
    TransferOp, branch_controls, effects_on, is_load, is_loop, loop_like, moved_shape, ops_named, region_inputs,
    terminator_controls, view_root)
from ...dialect.togsim import (
    RuntimeAttributeArrayOp, RuntimeAttributeElementOp, RuntimeAttributeIndexOp, RuntimeAttributeScalarOp)
from ...support.ir_utils import const_int, funcs, is_memref, next_op, walk
from ...support.passes import pass_name

NAME = pass_name(__name__)

SCALAR, ARRAY, ELEMENT, INDEX = (op.OPERATION_NAME for op in (
    RuntimeAttributeScalarOp, RuntimeAttributeArrayOp, RuntimeAttributeElementOp, RuntimeAttributeIndexOp))
RECORDS = (SCALAR, ARRAY, ELEMENT, INDEX)
PLUMBING = "togsim.runtime_attribute_plumbing"
"""Stamped on every op this pass makes besides the records: what feeds a record alone, which the TOG
does not compute node and the ELF and the sample erase with the records."""

MAX_RANK = 8

SLT = 2
"""arith.cmpi's predicate `slt`, as its attribute numbers it."""

_CASTS = ("arith.index_cast", "arith.index_castui", "arith.extsi", "arith.extui", "arith.trunci")

SOURCES = "togsim.runtime_attribute_sources"
"""Stamped on every record: the function arguments its value is read from, by argument number -- what a
run must hold as the launch did for its records to be the launch's."""

RECORD_ID = "runtime_attribute"
"""A gather transfer's own attribute: the id of the index record its indices are snapshotted in."""

UNRECORDED = "togsim.runtime_attribute_unrecorded"
"""Stamped on a gather or a read whose record has no static capacity, with the refusal: the ELF runs
without it, and the TOG, which would read it, is refused there."""

TABLE_STAMP = "togsim.runtime_attribute_table"
"""On the module, once marked: the attribute table of its records, as JSON ({"table_hash", "attributes"}), which
the lowering of the records and the TOG build find again in the records they read."""

Read = namedtuple("Read", "op value loops")
Sink = namedtuple("Sink", "op value kind")
Dim = namedtuple("Dim", "loop stride lb ub step ahead")


def refuse(message):
    """The kernel stops at the target-specific step for a value no runtime attribute can state."""
    return Refused(Reason.RUNTIME_ATTRIBUTE, "runtime attribute: " + message)


class NoCapacity(Refused):
    """A record no static capacity bounds: what the TOG cannot read, while the ELF needs no record."""

    def __init__(self, message):
        super().__init__(Reason.RUNTIME_ATTRIBUTE, "runtime attribute: " + message)


def refuse_unrecorded(module):
    """The refusal of the first gather or read of `module` left unrecorded for want of a capacity."""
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
    """The module as if this pass had not run: every record erased, a scalar and an element by their value, then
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
        if o.name in (ARRAY, INDEX):
            got["capacity"] = list(ir.DenseI64ArrayAttr(o.attributes["capacity"]))
        if o.name == INDEX:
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


def constant_step(yielded, arg, casts=_CASTS):
    """The constant `yielded` adds to the iter_arg `arg` each trip, through `casts`, or None when it is not `arg` plus one."""
    from mlir.ir import BlockArgument
    v, step = yielded, 0
    while v != arg:
        if isinstance(v, BlockArgument):
            return None
        op = v.owner.operation
        ops = list(op.operands)
        if op.name in casts:
            v = ops[0]
        elif op.name in ("arith.addi", "arith.subi") and const_int(ops[1]) is not None:
            step += const_int(ops[1]) * (1 if op.name == "arith.addi" else -1)
            v = ops[0]
        elif op.name == "arith.addi" and const_int(ops[0]) is not None:
            step += const_int(ops[0])
            v = ops[1]
        else:
            return None
    return step


def _short(op):
    return " ".join(str(getattr(op, "operation", op)).split("\n")[0].split())[:120]


class _Marker:
    """The analysis of one function: its sinks, the reads they rest on, and the records they take."""

    def __init__(self, func):
        import mlir.ir as ir
        self.ir = ir
        self.func = func
        self._ops = None
        self._writers = None
        self.values = []

    @property
    def ops(self):
        """Every op of the function, in program order."""
        if self._ops is None:
            self._ops = walk(self.func)
        return self._ops

    def at(self, op):
        """`op`'s place in program order: the key it is known by here."""
        return next(k for k, o in enumerate(self.ops) if _same(o, op))

    def vkey(self, v):
        """The key value `v` is known by here."""
        for k, x in enumerate(self.values):
            if x == v:
                return k
        self.values.append(v)
        return len(self.values) - 1

    def loops_of(self, op):
        """The loops enclosing `op` inside the function, outermost first; no record is indexed by the
        trips of a loop with no iv."""
        out, p = [], _parent_op(op)
        while p is not None and not _same(p, self.func):
            if loop_like(p) is not None:
                out.append(p)
            elif is_loop(p):
                raise NoCapacity(f"attribute of {_short(op)} has no trip to be indexed by in {_short(p)}, "
                                 f"a loop with no iv")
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
        their inits and yields, ending at a loop iv, a function argument or a read; a reduction's combiner argument rests
        on the reduction's operands; any other block argument is refused."""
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
        if self.is_read(op):
            return [op]
        loop = loop_like(op)
        if loop is not None:
            _, init, yielded = loop.iter_args[list(op.results).index(value)]
            return self.reads_of(init, seen) + (self.reads_of(yielded, seen) if yielded is not None else [])
        out = []
        for v in op.operands:
            if not is_memref(v):
                out += self.reads_of(v, seen)
        k = list(op.results).index(value)
        for region in op.regions:
            for block in region.blocks:
                term = list(block.operations)[-1].operation
                if k < len(term.operands):
                    out += self.reads_of(term.operands[k], seen)
        return out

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
        reads = [Read(r, self.result_of(r), self.loops_of(r)) for r in reached]
        reads += [Read(c.owner.operation, c, []) for c in conditions]
        plans = [(self.at(r.op), "read", r, self.planned(r.op, lambda r=r: self.array_plan(r)) if r.loops
                  else None) for r in reads]
        plans += [(self.at(g), "gather", g, self.planned(g, lambda g=g: self.snapshot_of(g))) for g in gathers]
        plans = [p for p in sorted(plans, key=lambda p: p[0]) if p[3] is not False]
        for i, (_, kind, what, plan) in enumerate(plans):
            seen = []
            src = self.buffer_sources(what.opview.gather_indices, seen) if kind == "gather" else \
                self.read_sources(what.op, seen)
            if kind == "gather":
                made = self.record_snapshot(what, plan, i)
            elif plan is None:
                made = self.record_scalar(what, i)
            else:
                made = self.record_array(what, plan, i)
            for rec in made:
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
        """The function arguments what `op` reads comes from: its buffers' and its other operands'."""
        out = set()
        for v in op.operands:
            out |= self.buffer_sources(v, seen) if is_memref(v) else self.value_sources(v, seen)
        return out

    def buffer_sources(self, mem, seen):
        """The function arguments the contents of `mem` come from: the argument its view rests on, else
        what every op writing that buffer reads (a load its DRAM view and address)."""
        ir = self.ir
        root = view_root(mem)
        if _in(root, seen):
            return set()
        seen.append(root)
        if isinstance(root, ir.BlockArgument) and _same(root.owner.owner, self.func):
            return {root.arg_number}
        out = set()
        for o in self.writers_of(root):
            out |= self.read_sources(o, seen)
        return out

    def writers_of(self, root):
        """The ops that write a view of buffer `root`, in program order: grouped by root once for the
        function, as every buffer_sources call would otherwise scan every op's operands again."""
        if self._writers is None:
            self._writers = []
            for o in self.ops:
                for v in o.operands:
                    if not (is_memref(v) and "write" in effects_on(o, v)):
                        continue
                    r = view_root(v)
                    group = next((g for k, g in self._writers if _same(k, r)), None)
                    if group is None:
                        group = []
                        self._writers.append((r, group))
                    if not group or not _same(group[-1], o):
                        group.append(o)
        return next((g for k, g in self._writers if _same(k, root)), [])

    def write_before(self, op, root):
        """The op of `op`'s block whose write of buffer `root` is the last before `op`: the one `op` reads. None where that
        write is in a region of an op of the block, or in none of its ops."""
        writers = self.writers_of(root)
        ops = [o.operation for o in op.block.operations]
        for o in reversed(ops[:next(k for k, o in enumerate(ops) if _same(o, op))]):
            if _in(o, writers):
                return o
            if len(o.regions) and any(_in(x, writers) for x in walk(o)):
                return None
        return None

    def planned(self, op, plan):
        """`plan()`, or False with `op` stamped UNRECORDED when no static capacity bounds its record."""
        try:
            return plan()
        except NoCapacity as e:
            op.attributes[UNRECORDED] = self.ir.StringAttr.get(str(e))
            return False

    def array_plan(self, read):
        """array_of(read) and the capacity of each of its dims."""
        source, outer, const, dims = self.array_of(read)
        return source, outer, const, dims, self.capacity(source, dims, read)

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
                raise NoCapacity(f"attribute of the index snapshot of {_short(op)} has no static capacity "
                                 f"on dim {len(caps)}")
            caps.append(max(1, -(-(ub - lb) // step)))
        return loops, shape, caps

    def record_snapshot(self, op, plan, i):
        """G just before the indirect transfer, which takes its id: its index tile at the trips of the loops around it,
        with the transfer's bounds, which mask it."""
        from mlir.dialects import arith
        ir = self.ir
        loops, shape, caps = plan
        idx = ir.IndexType.get()
        made = []

        def keep(v):
            made.append(v.owner.operation)
            return v

        def cst(k):
            return keep(arith.ConstantOp(idx, ir.IntegerAttr.get(idx, k)).result)

        def index(v):
            if isinstance(v, int):
                return cst(v)
            return v if isinstance(v.type, ir.IndexType) else keep(arith.IndexCastOp(idx, v).result)

        with ir.InsertionPoint(op), op.location:
            trips, extents = [], []
            for loop in loops:
                got = loop_like(loop)
                step = got.steps[0] if isinstance(got.steps[0], int) else const_int(got.steps[0])
                t = keep(arith.SubIOp(index(got.ivs[0]), index(got.lbs[0])).result)
                trips.append(keep(arith.DivSIOp(t, cst(step)).result) if step != 1 else t)
                span = keep(arith.SubIOp(index(got.ubs[0]), index(got.lbs[0])).result)
                extents.append(keep(arith.MaxSIOp(keep(arith.CeilDivSIOp(span, cst(step)).result),
                                                  cst(0)).result))
            bounds = list(op.opview.bounds)
            attrs = self.attrs(i, len(loops) + len(shape), capacity=caps + shape)
            op.attributes[RECORD_ID] = attrs["id"]
            attrs["operandSegmentSizes"] = ir.DenseI32ArrayAttr.get([1, len(trips), len(extents), len(bounds)])
            rec = ir.Operation.create(INDEX, results=[], attributes=attrs,
                                      operands=[op.opview.gather_indices] + trips + extents + bounds)
        for o in made:
            o.attributes[PLUMBING] = ir.UnitAttr.get()
        return [rec]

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

    def yield_record(self, read, rec):
        """Every use of the read value but `rec`'s own takes what `rec` yields."""
        for use in list(read.value.uses):
            owner = use.owner.operation if hasattr(use.owner, "operation") else use.owner
            if not _same(owner, rec):
                owner.operands[use.operand_number] = rec.results[0]

    def record_scalar(self, read, i):
        ir = self.ir
        with ir.InsertionPoint(next_op(read.op)), read.op.location:
            rec = ir.Operation.create(SCALAR, results=[read.value.type], operands=[read.value],
                                      attributes=self.attrs(i, 0))
        self.yield_record(read, rec)
        return [rec]

    def array_of(self, read):
        """(source, outer terms, constant, dims) of the DRAM elements an in-loop read takes over every
        trip of the loops it moves with, refused where the address is no affine function of their trips
        and of values defined above the nest."""
        source, address = self.dram_address(read)
        root = view_root(source)
        if any(is_memref(v) and _same(view_root(v), root) and "write" in effects_on(o, v)
               for o in self.ops for v in o.operands):
            raise refuse(f"{_short(read.op)} reads {_short(source.owner)}, which the kernel also writes")
        terms, const = self.affine(address, read)
        dims = []
        for loop in read.loops:
            stride = terms.pop(("trip", self.at(loop)), 0)
            if stride:
                lb, ub, step = self.bounds_of(loop, read)
                dims.append(Dim(loop, stride, lb, ub, step, self.tested_ahead(loop, read.op)))
        if len(dims) > MAX_RANK:
            raise refuse(f"the record of {_short(read.op)} would have rank {len(dims)}, above {MAX_RANK}")
        return source, [(self.values[k], c) for (_, k), c in terms.items()], const, dims

    def dram_address(self, read):
        """(the DRAM memref, the element index into it) of what `read` reads: its own index when it
        reads DRAM, or a tile that is the DRAM tensor whole (_is_whole_tensor), else the address the load transfer
        filling its scratchpad element in the same trip reads: the buffer's one writer, or the last of them before the
        read; a tile anything else writes is a value the kernel computed."""
        op = read.op
        mem = next(v for v in op.operands if is_memref(v))
        root = view_root(mem)
        if self.ir.MemRefType(root.type).memory_space is None:
            idx = [v for v in op.operands if not is_memref(v)]
            if self.ir.MemRefType(mem.type).rank != 1 or len(idx) != 1:
                raise refuse(f"{_short(op)} reads DRAM through a memref of other than one dim")
            return mem, idx[0]
        writers = self.writers_of(root)
        w = writers[0] if len(writers) == 1 else self.write_before(op, root)
        if w is None or w.name != TransferOp.OPERATION_NAME or not is_load(w):
            raise refuse(f"a TOG-side value rests on {_short(op)}, a value the kernel computed inside "
                         f"{_short(read.loops[-1])}")
        if len(writers) == 1 and mem == root and self._is_whole_tensor(w):
            return w.opview.dram, op.operands[len(op.operands) - 1]
        if [self.at(x) for x in self.loops_of(w)] != [self.at(x) for x in read.loops]:
            raise refuse(f"{_short(op)} reads a tile {_short(w)} fills in another trip")
        tx = w.opview
        if (tx.gather_indices is not None or tx.bounded_dims is not None or "subview" in w.attributes
                or "delinearize" in w.attributes):
            raise refuse(f"{_short(op)} reads a tile {_short(w)} fills by a gather, a mask or in pieces")
        n = 1
        for d in moved_shape(w):
            n *= d
        if n != 1 or self.ir.MemRefType(tx.dram.type).rank != 1:
            raise refuse(f"{_short(op)} reads one element of a {n}-element tile {_short(w)}")
        return tx.dram, tx.dram_offset

    def _is_whole_tensor(self, load):
        """Whether `load`, in no loop, fills a tile of one lane with a DRAM tensor of one dim whole: the tile's elements
        are the tensor's."""
        tx = load.opview
        dram, tile = self.ir.MemRefType(tx.dram.type), self.ir.MemRefType(tx.sram.type)
        return (not self.loops_of(load) and tx.gather_indices is None and tx.bounded_dims is None
                and const_int(tx.dram_offset) == 0 and tile.shape == [1, *dram.shape])

    def bounds_of(self, loop, read):
        """(lb, ub, step) of a loop an in-loop read moves with: bounds defined above the loop nest, a
        step that is a positive constant."""
        got = loop_like(loop)
        lb, ub, step = got.lbs[0], got.ubs[0], got.steps[0]
        step = step if isinstance(step, int) else const_int(step)
        if step is None or step <= 0:
            raise refuse(f"the step of {_short(loop)} rests on a value that is no positive constant")
        for b in (lb, ub):
            if not isinstance(b, int) and not self.above(b, read.loops[0]):
                raise refuse(f"the base, or trip count of {_short(loop)}, of {_short(read.op)} is "
                             f"defined inside the loop nest")
        return lb, ub, step

    def tested_ahead(self, loop, op):
        """How far ahead of the counter of `loop` a branch around `op` in it finds the loop not ended yet, 0 where none
        tests it: the trips `op` runs in end that much earlier than the loop's."""
        got, ahead = loop_like(loop), 0
        inner, p = op, _parent_op(op)
        while not _same(p, loop):
            test = None if p.name != "scf.if" or isinstance(p.operands[0], self.ir.BlockArgument) else p.operands[0].owner
            if (test is not None and test.name == "arith.cmpi" and inner.block == p.regions[0].blocks[0]
                    and test.operation.attributes["predicate"].value == SLT and test.operands[1] == got.ubs[0]):
                ahead = max(ahead, constant_step(test.operands[0], got.ivs[0], casts=()) or 0)
            inner, p = p, _parent_op(p)
        return ahead

    def above(self, v, loop):
        """Whether `v` is defined outside `loop`."""
        o = v.owner.owner if isinstance(v, self.ir.BlockArgument) else v.owner
        o = None if o is None else o.operation
        while o is not None:
            if _same(o, loop):
                return False
            o = _parent_op(o)
        return True

    def affine(self, v, read, stack=()):
        """`v` as ({term: coefficient}, constant): a term a loop's trip ("trip", at(loop)) or a value
        defined above the nest ("value", vkey(v)). Refused when it rests on a read, a non-affine op or
        an iter_arg that is no induction."""
        c = const_int(v)
        if c is not None:
            return {}, c
        if self.above(v, read.loops[0]):
            return {("value", self.vkey(v)): 1}, 0
        if isinstance(v, self.ir.BlockArgument):
            owner = v.owner.owner.operation
            loop = loop_like(owner)
            if loop is not None and any(iv == v for iv in loop.ivs):
                lb, _, step = self.bounds_of(owner, read)
                terms, const = ({}, lb) if isinstance(lb, int) else ({("value", self.vkey(lb)): 1}, 0)
                terms[("trip", self.at(owner))] = step
                return terms, const
            if loop is not None:
                return self.induction(v, owner, loop, read, stack)
            raise refuse(f"the address of {_short(read.op)} rests on a block argument of {_short(owner)}")
        op = v.owner.operation
        if self.is_read(op):
            raise refuse(f"the address of {_short(read.op)} rests on {_short(op)}, read earlier in the "
                         f"same trip (two-level indirection)")
        if _in(op, stack):
            raise refuse(f"the address of {_short(read.op)} is not affine in the trips of its loops")
        ops = list(op.operands)
        stack = stack + (op,)
        if op.name in _CASTS:
            return self.affine(ops[0], read, stack)
        if op.name in ("arith.addi", "arith.subi"):
            (ta, ca), (tb, cb) = self.affine(ops[0], read, stack), self.affine(ops[1], read, stack)
            sign = 1 if op.name == "arith.addi" else -1
            out = dict(ta)
            for t, k in tb.items():
                out[t] = out.get(t, 0) + sign * k
            return {t: k for t, k in out.items() if k}, ca + sign * cb
        if op.name == "arith.muli":
            (ta, ca), (tb, cb) = self.affine(ops[0], read, stack), self.affine(ops[1], read, stack)
            if ta and tb:
                raise refuse(f"the address of {_short(read.op)} moves with a trip by a non-constant "
                             f"{_short(op)}")
            (t, c), k = ((ta, ca), cb) if not tb else ((tb, cb), ca)
            return {x: y * k for x, y in t.items() if y * k}, c * k
        if self.rests_on_a_read(v):
            raise refuse(f"the address of {_short(read.op)} rests on {_short(op)}, read earlier in the "
                         f"same trip (two-level indirection)")
        raise refuse(f"the address of {_short(read.op)} is not affine in the trips of its loops: "
                     f"{_short(op)}")

    def rests_on_a_read(self, v):
        try:
            return bool(self.reads_of(v))
        except Refused:
            return True

    def induction(self, v, owner, loop, read, stack):
        """An iter_arg as its init plus a constant per trip when its yield is itself plus one; refused
        as a chase or an accumulation when its yield rests on a read."""
        _, init, yielded = next(t for t in loop.iter_args if t[0] == v)
        step = constant_step(yielded, v) if yielded is not None else None
        if step is not None:
            terms, const = self.affine(init, read, stack)
            terms = dict(terms)
            key = ("trip", self.at(owner))
            terms[key] = terms.get(key, 0) + step
            return {t: k for t, k in terms.items() if k}, const
        got = self.reads_of(yielded) if yielded is not None else []
        if got and self.passes_through(yielded, got[0]):
            raise refuse(f"the address of {_short(read.op)} rests on {_short(got[0])}, which an earlier "
                         f"trip of {_short(owner)} read (pointer chasing)")
        if got:
            raise refuse(f"the address of {_short(read.op)} rests on an iter_arg, which accumulates data "
                         f"read in {_short(owner)}")
        raise refuse(f"the address of {_short(read.op)} rests on an iter_arg of {_short(owner)} that is "
                     f"no induction")

    def passes_through(self, v, op):
        """Whether `v` is the result of `op` but for integer casts."""
        while not isinstance(v, self.ir.BlockArgument):
            o = v.owner.operation
            if _same(o, op):
                return True
            if o.name not in _CASTS:
                return False
            v = o.operands[0]
        return False

    def capacity(self, source, dims, read):
        """Each dim's bound on its size: its loop's trip count when its bounds are constants, else
        how many elements of `source` its stride reaches; refused when neither is static."""
        ir = self.ir
        ty = ir.MemRefType(source.type)
        numel = ty.shape[0] if ty.shape[0] != ir.ShapedType.get_dynamic_size() else None
        out = []
        for d, dim in enumerate(dims):
            lb = dim.lb if isinstance(dim.lb, int) else const_int(dim.lb)
            ub = dim.ub if isinstance(dim.ub, int) else const_int(dim.ub)
            if lb is not None and ub is not None:
                out.append(max(1, -(-(ub - lb - dim.ahead) // dim.step)))
            elif numel is not None:
                out.append((numel - 1) // abs(dim.stride) + 1)
            else:
                raise NoCapacity(f"attribute of {_short(read.op)} has no static capacity on dim {d}")
        return out

    def record_array(self, read, plan, i):
        """The array record before the outermost loop, its base and sizes made there; the element at the read,
        its trips made beside it."""
        from mlir.dialects import arith
        ir = self.ir
        source, outer, const, dims, cap = plan
        idx = ir.IndexType.get()
        made = []

        def keep(v):
            made.append(v.owner.operation)
            return v

        def cst(n):
            return keep(arith.ConstantOp(idx, ir.IntegerAttr.get(idx, n)).result)

        def index(v):
            if isinstance(v, int):
                return cst(v)
            return v if isinstance(v.type, ir.IndexType) else keep(arith.IndexCastOp(idx, v).result)

        with ir.InsertionPoint(read.loops[0]), read.op.location:
            base = cst(const)
            for v, k in outer:
                base = keep(arith.AddIOp(base, keep(arith.MulIOp(index(v), cst(k)).result)).result)
            extents = []
            for d in dims:
                span = keep(arith.SubIOp(index(d.ub), index(d.lb)).result)
                if d.ahead:
                    span = keep(arith.SubIOp(span, cst(d.ahead)).result)
                trips = keep(arith.CeilDivSIOp(span, cst(d.step)).result)
                extents.append(keep(arith.MaxSIOp(trips, cst(0)).result))
            whole = ir.Operation.create(ARRAY, results=[], operands=[source, base] + extents,
                                        attributes=self.attrs(i, len(dims), strides=[d.stride for d in dims],
                                                              capacity=cap))
        with ir.InsertionPoint(next_op(read.op)), read.op.location:
            trips = []
            for d in dims:
                t = keep(arith.SubIOp(index(loop_like(d.loop).ivs[0]), index(d.lb)).result)
                trips.append(keep(arith.DivSIOp(t, cst(d.step)).result) if d.step != 1 else t)
            rec = ir.Operation.create(ELEMENT, results=[read.value.type], operands=[read.value] + trips,
                                      attributes=self.attrs(i, len(dims)))
        self.yield_record(read, rec)
        for o in made:
            o.attributes[PLUMBING] = ir.UnitAttr.get()
        return [whole, rec]
