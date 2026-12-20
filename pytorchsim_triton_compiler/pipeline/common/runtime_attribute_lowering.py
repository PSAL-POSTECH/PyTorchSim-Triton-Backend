"""What the target's lower-runtime-attributes passes share: each record a call of the wrapper's write with its sizes
and values, staged in one buffer the largest record fits; the table and its hash on the module as TABLE, which
the codegen step writes into the manifest and the wrapper into the record file's header. The target states only how
an element of a lane's bank is read (read_bank)."""
import math

from ...contract.kernel_object import RUNTIME_ATTRIBUTE_WRITE
from ...dialect.pytorchsim import moved_shape
from ...support.ir_utils import walk
from ..target_independent.mark_runtime_attributes import (
    ARRAY, INDEX, PLUMBING, SCALAR, attribute_table, verify_table, erase_records, gather_pairs, records, table_text)

TABLE = "togsim.runtime_attributes"
"""The module attribute stating the table: {"table_hash", "attributes": [{id, rank, capacity, fill,
elem_bits, sources}]}, as JSON; `sources` the function arguments (by number) a record is read from."""

STAGING = "__pytorchsim_runtime_attribute_staging"


def lower(module, name, read_bank, *, timing=False, subtarget=None, vectorlane=None):
    """Lower every record of `module`, a gather's index tile read by `read_bank(module, source, lane, offset,
    subtarget)`; the timed binary (`timing`) has none, as if never marked. `name` is the pass's, for what it refuses."""
    recs = records(module)
    if not recs:
        return
    if timing:
        erase_records(module)
        return
    table = attribute_table(recs)
    attributes = [table[k] for k in sorted(table)]
    verify_table(module, attributes, name)
    _Lowering(module, table, staging_bytes(attributes), subtarget, vectorlane, read_bank).lower(recs)
    import mlir.ir as ir
    module.operation.attributes[TABLE] = ir.StringAttr.get(table_text(attributes))


def record_bytes(a):
    """The most bytes one record of attribute `a` writes: its sizes, then its values -- a scalar or array
    record its capacity of i64, an index record one trip's row of `elem_bits` entries."""
    rows = a["capacity"][a["fill"]:] if a["fill"] is not None else a["capacity"]
    return 8 * a["rank"] + -(-math.prod(rows) * a["elem_bits"] // 64) * 8


def staging_bytes(attributes):
    """The staging buffer's size: the largest record any attribute writes."""
    return max(record_bytes(a) for a in attributes)


class _Lowering:
    """The calls one module's records lower to, through the staging global."""

    def __init__(self, module, table, nbytes, subtarget, lanes, read_bank):
        import mlir.ir as ir
        self.ir = ir
        self.module = module
        self.table = table
        self.subtarget, self.lanes, self.read_bank = subtarget, lanes, read_bank
        self.i64 = ir.IntegerType.get_signless(64)
        self.i32 = ir.IntegerType.get_signless(32)
        self.idx = ir.IndexType.get()
        self.bytes_type = ir.MemRefType.get([nbytes], ir.IntegerType.get_signless(8))
        self.temps = {}
        self.gathers = {}
        with ir.InsertionPoint.at_block_begin(module.body), ir.Location.unknown():
            ir.Operation.create("memref.global", attributes={
                "sym_name": ir.StringAttr.get(STAGING), "sym_visibility": ir.StringAttr.get("private"),
                "type": ir.TypeAttr.get(self.bytes_type), "initial_value": ir.UnitAttr.get(),
                "alignment": ir.IntegerAttr.get(self.i64, 64)})
            ir.Operation.create("func.func", regions=1, attributes={
                "sym_name": ir.StringAttr.get(RUNTIME_ATTRIBUTE_WRITE), "sym_visibility": ir.StringAttr.get("private"),
                "function_type": ir.TypeAttr.get(ir.FunctionType.get([self.i32, self.i64, self.i64], []))})

    def lower(self, recs):
        for tx, g in gather_pairs(recs).items():
            self.gathers.setdefault(g, tx)
        for o in recs:
            slot = self.table[self.ir.IntegerAttr(o.attributes["id"]).value]
            with self.ir.InsertionPoint(o), o.location:
                if o.name == SCALAR:
                    self.scalar(o, slot)
                elif o.name == ARRAY:
                    self.array(o, slot)
                elif o.name == INDEX:
                    self.snapshot(o, slot)
            if len(o.results):
                o.results[0].replace_all_uses_with(o.operands[0])
            o.erase()
        for o in reversed([o for o in walk(self.module.operation) if PLUMBING in o.attributes]):
            if all(not list(r.uses) for r in o.results):
                o.erase()

    def bytes(self):
        from mlir.dialects import memref
        return memref.GetGlobalOp(self.bytes_type, STAGING).result

    def words(self, n):
        """The staging buffer's head as `n` i64 words."""
        from mlir.dialects import memref
        return memref.ViewOp(self.ir.MemRefType.get([n], self.i64), self.bytes(), self.cst(0), []).result

    def cst(self, n, ty=None):
        from mlir.dialects import arith
        ty = ty or self.idx
        return arith.ConstantOp(ty, self.ir.IntegerAttr.get(ty, n)).result

    def as_i64(self, v):
        from mlir.dialects import arith
        if isinstance(v.type, self.ir.IndexType):
            return arith.IndexCastOp(self.i64, v).result
        width = self.ir.IntegerType(v.type).width
        if width == 64:
            return v
        return arith.ExtSIOp(self.i64, v).result if width < 64 else arith.TruncIOp(self.i64, v).result

    def store(self, row, at, value):
        from mlir.dialects import memref
        memref.StoreOp(value, row, [self.cst(at) if isinstance(at, int) else at])

    def write(self, slot, buffer, nbytes):
        """The call writing record `slot` of `nbytes` (an i64 value or a constant) from `buffer`."""
        from mlir.dialects import arith, memref
        at = memref.ExtractAlignedPointerAsIndexOp(buffer).result
        n = self.cst(nbytes, self.i64) if isinstance(nbytes, int) else nbytes
        self.ir.Operation.create("func.call", results=[], operands=[
            self.cst(slot["id"], self.i32), arith.IndexCastOp(self.i64, at).result, n],
            attributes={"callee": self.ir.FlatSymbolRefAttr.get(RUNTIME_ATTRIBUTE_WRITE)})

    def temp(self, o):
        """The i64 stack temporary of `o`'s function, made at its entry."""
        from mlir.dialects import memref
        f = o.parent
        while f.name != "func.func":
            f = f.parent
        key = f.attributes["sym_name"]
        if str(key) not in self.temps:
            entry = f.regions[0].blocks[0]
            with self.ir.InsertionPoint.at_block_begin(entry):
                self.temps[str(key)] = memref.AllocaOp(self.ir.MemRefType.get([1], self.i64), [], []).result
        return self.temps[str(key)]

    def scalar(self, o, slot):
        """The value stored to the stack temporary and written: rank 0, so no sizes."""
        t = self.temp(o)
        self.store(t, 0, self.as_i64(o.operands[0]))
        self.write(slot, t, 8)

    def array(self, o, slot):
        """The sizes staged, then each element of `source[base + sum(t_d * strides_d)]` below the
        capacity packed row-major by those sizes, and the record written: as many values as the
        sizes hold, at most the capacity, which the conversion holds the sizes to."""
        from mlir.dialects import arith, memref, scf
        ir = self.ir
        rec = o.opview
        strides = list(ir.DenseI64ArrayAttr(o.attributes["strides"]))
        cap = math.prod(slot["capacity"])
        extents = list(rec.extents)
        row = self.words(slot["rank"] + cap)
        for d, e in enumerate(extents):
            self.store(row, d, arith.IndexCastOp(self.i64, e).result)
        values = slot["rank"]

        def body(trips):
            lin, at = self.cst(0), rec.base
            for t, e, s in zip(trips, extents, strides):
                lin = arith.AddIOp(arith.MulIOp(lin, e).result, t).result
                at = arith.AddIOp(at, arith.MulIOp(t, self.cst(s)).result).result
            guard = scf.IfOp(arith.CmpIOp(arith.CmpIPredicate.slt, lin, self.cst(cap)).result)
            with ir.InsertionPoint(guard.then_block):
                v = memref.LoadOp(rec.source, [at]).result
                self.store(row, arith.AddIOp(lin, self.cst(values)).result, self.as_i64(v))
                scf.YieldOp([])

        def nest(k, trips):
            if k == len(extents):
                body(trips)
                return
            loop = scf.ForOp(self.cst(0), extents[k], self.cst(1))
            with ir.InsertionPoint(loop.body):
                nest(k + 1, trips + [loop.induction_variable])
                scf.YieldOp([])

        nest(0, [])
        count = self.cst(1)
        for e in extents:
            count = arith.MulIOp(count, e).result
        count = arith.MinSIOp(count, self.cst(cap)).result
        nbytes = arith.MulIOp(arith.AddIOp(count, self.cst(values)).result, self.cst(8)).result
        self.write(slot, row, arith.IndexCastOp(self.i64, nbytes).result)

    def snapshot(self, o, slot):
        """At every trip of the loops around a gather, one record: the sizes (the trips', then the
        row's) staged, then the trip's row -- each entry of the index tile read from its lane's bank by the
        read_bank, 0 where a bounds masks the element -- and written."""
        from mlir.dialects import arith, memref, scf
        ir = self.ir
        rec = o.opview
        src = ir.MemRefType(rec.source.type)
        shape, bits = list(src.shape), slot["elem_bits"]
        trips, extents = list(rec.indices), list(rec.extents)
        tail = slot["capacity"][len(trips):]
        n = math.prod(tail)
        tx = self.gather_of(o)
        head_words = self.words(slot["rank"])
        for d, e in enumerate(extents):
            self.store(head_words, d, arith.IndexCastOp(self.i64, e).result)
        for k, e in enumerate(tail):
            self.store(head_words, len(extents) + k, self.cst(e, self.i64))
        view = memref.ViewOp(ir.MemRefType.get([n], src.element_type), self.bytes(),
                             self.cst(8 * slot["rank"]), []).result
        axis = None if tx.gather_dim is None else tx.gather_dim.value
        if axis is None:
            subview = list(moved_shape(tx.operation))
        else:
            head = tail[0]
            big = next((d for d, k in enumerate(shape) if k != 1), len(shape) - 1)
            subview = [head if d == big else k for d, k in enumerate(shape)]
        masked = self.held_masks(tx, tail)
        loop = scf.ForOp(self.cst(0), self.cst(math.prod(subview)), self.cst(1))
        with ir.InsertionPoint(loop.body):
            e = loop.induction_variable
            at = [arith.RemUIOp(arith.DivUIOp(e, self.cst(math.prod(subview[d + 1:]))).result, self.cst(subview[d])).result
                  for d in range(len(subview))]
            v = self.read_entry(rec.source, shape, at)
            off = None
            for d, low, high in masked:
                out = arith.OrIOp(arith.CmpIOp(arith.CmpIPredicate.slt, at[d], low).result,
                                  arith.CmpIOp(arith.CmpIPredicate.sge, at[d], high).result).result
                off = out if off is None else arith.OrIOp(off, out).result
            if off is not None:
                v = arith.SelectOp(off, arith.ConstantOp(v.type, ir.IntegerAttr.get(v.type, 0)).result, v).result
            memref.StoreOp(v, view, [e])
            scf.YieldOp([])
        self.write(slot, self.bytes(), 8 * slot["rank"] + n * bits // 8)

    def read_entry(self, source, shape, at):
        """The entry of scratchpad buffer `source` at tile coordinate `at`, from the lane's bank and the offset in
        it that the DMA's walk of the tile gives (bank_block_strides), read by read_bank."""
        from mlir.dialects import arith
        from ...support.bank_layout import bank_block_strides, bank_strides, is_uniform
        from ...support.ir_utils import strides_and_offset
        strides = list(bank_strides(source))
        lane = None
        if not is_uniform(source) and shape:
            outer, strides = bank_block_strides(shape, strides, 0, self.lanes)
            if outer > 1:
                lane = arith.RemUIOp(at[0], self.cst(self.lanes)).result
                at = [arith.DivUIOp(at[0], self.cst(self.lanes)).result] + at[1:]
            else:
                lane = at[0]
                at = [self.cst(0)] + at[1:]
        offset = self.cst(strides_and_offset(source.type)[1])
        for c, s in zip(at, strides):
            offset = arith.AddIOp(offset, c if s == 1 else arith.MulIOp(c, self.cst(s)).result).result
        return self.read_bank(self.module, source, lane, offset, self.subtarget)

    def gather_of(self, o):
        """The first indirect transfer the snapshot `o` is the record of (gather_pairs), whose gather axis
        bounds are read where `o` sits."""
        if o not in self.gathers:
            raise RuntimeError(f"an index snapshot has no gather after it: {o}")
        return self.gathers[o].opview

    def held_masks(self, tx, tail):
        """[(dim of the row, low, high)] of each masked axis the snapshot row holds: every one of a whole-tile
        row (no gather axis); a row per position holds none, the DMA states what a mask cuts."""
        if tx.gather_dim is not None:
            return []
        bounds = list(tx.bounds)
        return [(a, bounds[2 * k], bounds[2 * k + 1])
                for k, a in enumerate(self.ir.IntegerAttr(x).value for x in tx.bounded_dims or [])]
