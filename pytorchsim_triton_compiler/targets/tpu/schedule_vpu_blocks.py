"""schedule_vpu_blocks: a block that drives a unit, its short loops opened into it, put in the order the in-order
core is through with soonest: a trip's work beside the trips around it, one head's beside the next one's.

An op goes once what it reads is there and a slot is free, the earliest op of the block first and none more than
WINDOW ops ahead of the first still to go, while the vector registers hold what is live. What a transfer moves is
not touched before all that stood ahead of its first use went: its wait goes there, and they run beside it. What an op takes and how
long it is comes from the machine (_Core); one that leaves any of _Core.KEYS unstated keeps its blocks.
Each unit's pushes keep their order and so do its pops. The module is then SOURCE_ORDER's and BLOCK_ORDER's."""
import bisect
import itertools
import sys

from ... import toolchain

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402
from mlir.dialects import arith, memref, vector  # noqa: E402

from ...passes.conversion.pytorchsim_to_llvm import READ_AGAIN  # noqa: E402
from ...passes.transforms.place_transfer_waits import awaited  # noqa: E402
from ...passes.utils.ir_utils import (  # noqa: E402
    clone_ops, const_index, const_int, eval_affine, loop_bounds, producer, strides_and_offset, trip_count, walk)
from . import mxu  # noqa: E402
from .pack import PACK_OP  # noqa: E402
from . import lower_matmul  # noqa: E402
from .lower_matmul import ADD_ATTR, ARRAY_ATTR, FORMAT_BF16, FORMAT_F32  # noqa: E402
from .pytorchsim_tpu import MxuMatmulOp  # noqa: E402
from .schedule_mxu_stream import (  # noqa: E402
    ANY, _access, _is_value, _is_vcix, _is_view_op, _linear, _root, _space, _unit_of, _xlu_unit)
from .schedule_vpu_loads import REGISTERS, SOURCE_ORDER, _width  # noqa: E402
from .schedule_vpu_stream import eup_registers  # noqa: E402

# The ops a loop may open into; how many ops past the first still to go one may go, and how many a mover (_movers)
# may; how many pushes may wait their turn with their loads done; and the vector registers what is live may take:
# all but v0, which a select's mask is read into, and one beside it.
OPEN, WINDOW, AHEAD, SOON, LIMIT = 1600, 60, 1500, 2, REGISTERS - 2

BLOCK_ORDER = "pytorchsim.block_order"
"""The module attribute this pass leaves where it ordered a run: place_spad_addresses places its addresses."""

ORDERED = ({"mxu"}, {"eup"})
"""The units a run drives where a pass before gave it its order: schedule_mxu_stream, schedule_vpu_stream."""

ROWS_A_WORD = {FORMAT_F32: 1, FORMAT_BF16: 2}
LOADS = ("affine.vector_load", "vector.transfer_read")
STORES = ("affine.vector_store", "vector.transfer_write")
ALIASES = ("vector.bitcast", "arith.bitcast", "vector.shape_cast", "vector.extract_strided_slice")
MASKED = ("arith.addf", "arith.subf", "arith.mulf", "arith.addi", "arith.subi", "arith.muli")
FOLDED = {"arith.addi": lambda a, b: a + b, "arith.subi": lambda a, b: a - b, "arith.muli": lambda a, b: a * b,
          "arith.shrui": lambda a, b: a >> b if a >= 0 else None, "arith.shli": lambda a, b: a << b}


def run(module, on_chip=(), **_):
    """Every run of ops between barriers but ORDERED's, its short loops opened, in _order's order, in a module
    where one of them drives a unit: vector work alone is schedule_vpu_loads'."""
    from ...driver import machine
    core = _Core.of(machine.subtarget(), machine.VLEN_BITS)
    if core is None:
        return module
    done, blocks = False, _open_loops(module)
    streamed = _streamed(module, core) if blocks else ()
    for block in blocks:
        _hold_masks(block, core.lanes)
        _split_masks(block)
        _split_wide(block, core)
    waits = awaited(module, on_chip) if blocks else {}
    for block in blocks:
        for stretch in _runs(block.operations, _hides_unit_ops):
            queues = _Queues(stretch, core, streamed)
            for ops in _runs(stretch, _is_barrier):
                if len(ops) > 1 and _units_of(ops) not in ORDERED:
                    _schedule(ops, core, queues, waits)
                    done = True
                queues.passed(ops)
    if done:
        for stated in (SOURCE_ORDER, BLOCK_ORDER):
            module.operation.attributes[stated] = ir.UnitAttr.get()
    return module


class _Core:
    """What the machine states of the core and its units: slots a cycle, latencies, queues."""

    KEYS = ("vpu_valu_slots", "vpu_spad_load_ports", "vpu_spad_store_ports", "vpu_spad_access_ports",
            "tpu_mxu_issue_slots", "tpu_xlu_issue_width", "tpu_misc_issue_width", "vpu_issue_width",
            "vpu_valu_latency_cycles", "vpu_vector_load_store_latency_cycles", "vpu_spad_latency_cycles",
            "tpu_mxu_delay_cycles", "tpu_mxu_queue_entries", "tpu_sfu_latency_cycles", "tpu_sfu_queue_registers",
            "tpu_xlu_bytes_per_cycle", "tpu_xlu_fold_latency_cycles", "tpu_xlu_move_latency_cycles")

    @classmethod
    def of(cls, subtarget, vlen):
        """The core of `subtarget`, or None for one that leaves one of KEYS unstated."""
        stated = {**subtarget.gem5, **subtarget.cp}
        return cls(subtarget, [int(stated[k]) for k in cls.KEYS], vlen) if all(k in stated for k in cls.KEYS) else None

    def __init__(self, subtarget, stated, vlen):
        (valu, load, store, port, mxu_width, xlu, misc, issue, self.valu, access, spad, self.mxu_delay, self.mxu_entries,
         self.eup, _, moved, self.xlu_fold, self.xlu_move) = stated
        self.subtarget, self.vlen, self.lanes = subtarget, vlen, subtarget.vector_lanes
        self.slots = {"valu": valu, "load": load, "store": store, "port": port, "mxu": mxu_width, "xlu": xlu, "eup": 1,
                      "misc": misc, "issue": issue, "mask": 1}
        self.load, self.eup_holds = access + spad, eup_registers(subtarget)
        self.xlu_rate = moved / self.lanes                       # a lane's bytes entering a cycle
        self.part = 1 << min(load, store).bit_length() - 1       # the registers a load or store takes in one cycle
        self.mxu = lower_matmul._shape(subtarget)

    def mxu_cycles(self, op):
        """The cycles matmul `op`'s rows take to enter the array."""
        fmt = _attr(op, "format")
        return _rows(op) / lower_matmul._rows_a_cycle(self.subtarget, self.mxu, fmt, ROWS_A_WORD.get(fmt, 4))

    def regs(self, v):
        """The vector registers value `v` takes: none for a scalar or a splat constant, one for a mask."""
        if not isinstance(v.type, ir.VectorType):
            return 0
        p = producer(v)
        if p is not None and p.name == "arith.constant" and ir.DenseElementsAttr(p.attributes["value"]).is_splat:
            return 0
        bits = _width(ir.VectorType(v.type).element_type)
        return 1 if bits == 1 else max(1, -(-_elements(v) * bits // self.vlen))


def _elements(v):
    n = 1
    for d in ir.VectorType(v.type).shape:
        n *= d
    return n


def _bytes(v):
    return _elements(v) * _width(ir.VectorType(v.type).element_type) // 8


def _group(n):
    """The registers a value of `n` keeps from others: the next power of two, by eights past eight."""
    return 0 if not n else 1 << (n - 1).bit_length() if n <= 8 else -(-n // 8) * 8


def _body(loop):
    return [o.operation for o in loop.regions[0].blocks[0].operations]


def _units_of(ops):
    """The units with a result to pop that `ops`, and what is under them, drive."""
    return {_unit_of(o) for op in ops for o in (op, *walk(op)) if _is_vcix(o)} - {"misc", ANY}


def _open_loops(module):
    """The blocks with a run of ops to order, its loops opened: a run goes on through a loop of a constant trip
    count that opens into no more than OPEN ops, none a barrier. None where no such run drives a unit."""
    sizes, blocks, loops, driven = {}, [], [], []

    def size(o):
        """How many ops `o` opens into, or None where it ends a run."""
        if o not in sizes:
            trips = trip_count(o) if o.name == "affine.for" else None
            if trips:
                inner = [size(x) for x in _body(o)[:-1]]
                n = None if None in inner else trips * sum(inner)
                sizes[o] = n if n is not None and n <= OPEN else None
            else:
                sizes[o] = None if _is_barrier(o) else int(o.name not in FOLDED and o.name != "affine.apply")
        return sizes[o]

    def visit(block):
        ops = [o.operation for o in block.operations]
        runs = [run for run in _runs(ops, lambda o: size(o) is None) if _units_of(run) not in ORDERED]
        if runs:
            blocks.append(block)
            loops.extend(x for run in runs for o in run for x in (o, *walk(o)) if x.name == "affine.for")
            driven.extend(run for run in runs if _units_of(run))
        for o in ops:
            if size(o) is None:
                for region in o.regions:
                    for inner in region.blocks:
                        visit(inner)

    for o in module.body.operations:
        for region in o.operation.regions:
            for block in region.blocks:
                visit(block)
    sizes.clear()
    if not driven:
        return []
    for loop in reversed(loops):
        _open(loop, trip_count(loop))
    return blocks


def _open(loop, trips):
    """`loop` replaced by its `trips` trips one after another, their index arithmetic on constants worked out."""
    body = loop.regions[0].blocks[0]
    ops, yielded = _body(loop)[:-1], list(_body(loop)[-1].operands)
    iv, carried = body.arguments[0], list(body.arguments[1:])
    first, _, step = loop_bounds(loop)
    values = list(loop.operands)[len(list(loop.operands)) - len(carried):]
    ip, held = ir.InsertionPoint(loop), {}

    def const(n):
        if n not in held:
            held[n] = const_index(n)
        return held[n]

    with ip, loop.location:
        for k in range(trips):
            m = {iv: const(first + k * step), **dict(zip(carried, values))}
            for o in ops:
                n = _folded(o, m)
                if n is None:
                    clone_ops([o], m, ip)
                else:
                    m[o.results[0]] = const(n)
            values = [m.get(v, v) for v in yielded]
    for r, v in zip(loop.results, values):
        r.replace_all_uses_with(v)
    loop.erase()


def _is_mask_cut(op):
    return op.name == "arith.trunci" and isinstance(op.results[0].type, ir.VectorType) and \
        _width(ir.VectorType(op.results[0].type).element_type) == 1


def _hold_masks(block, lanes):
    """A mask cut from the same loaded bytes again and again is cut once and kept as its bits: a load of them goes
    straight to the mask register, where the bytes' load, and, compare and move would."""
    ops, cuts, memory = [x.operation for x in block.operations], {}, _Memory()
    for at, o in enumerate(ops):
        p = producer(o.operands[0]) if _is_mask_cut(o) else None
        t = ir.VectorType(o.results[0].type) if p is not None and p.name in LOADS else None
        if t is None or t.rank != 1 or t.shape[0] % 8:
            continue
        base, place, first, size, _ = memory._span(p)
        if place is not None and mxu.is_fresh(_root(base)):
            cuts.setdefault((_root(base), t.shape[0], place, first, size), []).append((at, o))
    kept, wrote, roots = {}, {}, {key[0] for key, found in cuts.items() if len(found) > 1}
    for at, o in enumerate(ops):
        for x in [o, *walk(o)] if len(o.regions) else [o]:
            for root in _written(x) & roots:
                wrote.setdefault(root, []).append(at)
    for (root, n, *_), found in cuts.items():
        if len(found) < 2 or any(found[0][0] < at < found[-1][0] for at in wrote.get(root, ())):
            continue
        kept.setdefault((root, n), []).append([o for _, o in found])
    for (root, n), groups in kept.items():
        byte = ir.IntegerType.get_signless(8)
        made = producer(root)
        with ir.InsertionPoint(groups[0][0] if made is None else made), groups[0][0].location:
            bits = memref.AllocOp(ir.MemRefType.get([lanes, len(groups) * n // 8], byte, memory_space=ir.MemRefType(
                root.type).memory_space), [], []).result
        for k, (one, *again) in enumerate(groups):
            t, mask = ir.VectorType.get([n // 8], byte), ir.VectorType(one.results[0].type)
            here = ir.AffineMapAttr.get(ir.AffineMap.get(0, 0, [ir.AffineConstantExpr.get(at) for at in (0, k * n // 8)]))
            with ir.InsertionPoint(one), one.location:
                cut = ir.Operation.create(one.name, results=[mask], operands=[one.operands[0]])
                ir.Operation.create("affine.vector_store", operands=[
                    vector.BitCastOp(t, cut.results[0]).result, bits], attributes={"map": here})
                one.results[0].replace_all_uses_with(cut.results[0])
            for o in again:
                with ir.InsertionPoint(o), o.location:
                    held = ir.Operation.create("affine.vector_load", results=[t], operands=[bits], attributes={
                        "map": here, READ_AGAIN: ir.UnitAttr.get()}).results[0]
                    o.results[0].replace_all_uses_with(vector.BitCastOp(mask, held).result)
            for o in (one, *again):
                load = producer(o.operands[0])
                o.erase()
                if not list(load.results[0].uses):
                    load.erase()


def _written(op):
    """The buffers `op` may write: those it is handed, where it is no load and no view."""
    if op.name in LOADS or _is_view_op(op):
        return set()
    return {_root(v) for v in op.operands if isinstance(v.type, ir.MemRefType)}


def _split_masks(block):
    """Each cut of a vector to its lowest bits as the and and the compare it is run as, so that others' go between."""
    for o in [x.operation for x in block.operations]:
        if not _is_mask_cut(o):
            continue
        x, t = o.operands[0], ir.VectorType(o.operands[0].type)
        with ir.InsertionPoint(o), o.location:
            one, zero = (arith.ConstantOp(t, ir.DenseElementsAttr.get_splat(t, ir.IntegerAttr.get(t.element_type, k)))
                         .result for k in (1, 0))
            bit = arith.CmpIOp(arith.CmpIPredicate.ne, arith.AndIOp(x, one).result, zero).result
        o.results[0].replace_all_uses_with(bit)
        o.erase()


def _split_wide(block, core):
    """Each load and store of more than the registers its ports take a cycle as ones of that many side by side: a
    wide one runs on for cycles the vector ALU gets nothing in, one that fits goes behind a cycle's other work."""
    part = core.part
    for o in [x.operation for x in block.operations]:
        if o.name not in LOADS + STORES:
            continue
        load = o.name in LOADS
        v = (o.results if load else o.operands)[0]
        t, regs = ir.VectorType(v.type), core.regs(v)
        if t.rank != 1 or regs % part or regs // part not in (2, 4) or t.shape[0] % (regs // part) or \
                len(o.operands) != _plain_operands(o):
            continue
        n = t.shape[0] // (regs // part)
        kind = ir.VectorType.get([n], t.element_type)
        with ir.InsertionPoint(o), o.location:
            made = []
            for k in range(regs // part):
                if load:
                    made.append(_shifted(o, k * n, kind, None).results[0])
                else:
                    piece = vector.ExtractStridedSliceOp(kind, v, [k * n], [n], [1]).result
                    _shifted(o, k * n, None, piece)
            while len(made) > 1:
                made = [vector.ShuffleOp(a, b, list(range(2 * ir.VectorType(a.type).shape[0]))).result
                        for a, b in zip(made[::2], made[1::2])]
        if load:
            v.replace_all_uses_with(made[0])
        o.erase()


def _plain_operands(op):
    """How many operands a load or store has with no mask: its buffer, its indices, and a value or a padding."""
    base = op.operands[0 if op.name in LOADS else 1]
    if op.name.startswith("affine."):
        amap = ir.AffineMapAttr(op.attributes["map"]).value
        return amap.n_inputs + (1 if op.name in LOADS else 2)
    return ir.MemRefType(base.type).rank + 2


def _shifted(op, by, result, value):
    """A copy of load or store `op` `by` elements further on, of type `result` or storing `value`."""
    load, args = result is not None, list(op.operands)
    attrs = {op.attributes[i].name: op.attributes[i].attr for i in range(len(op.attributes))}
    if value is not None:
        args[0] = value
    if op.name.startswith("affine."):
        amap = ir.AffineMapAttr(op.attributes["map"]).value
        attrs["map"] = ir.AffineMapAttr.get(ir.AffineMap.get(
            amap.n_dims, amap.n_symbols, [*list(amap.results)[:-1], list(amap.results)[-1] + by]))
    elif by:
        last = (1 if load else 2) + ir.MemRefType(args[0 if load else 1].type).rank - 1
        at = const_int(args[last])
        args[last] = const_index(at + by) if at is not None else arith.AddIOp(args[last], const_index(by)).result
    return ir.Operation.create(op.name, results=[result] if load else [], operands=args, attributes=attrs)


def _folded(op, m):
    """The value of an index op whose operands are constants under the mapping `m`, or None."""
    if len(op.results) != 1 or not isinstance(op.results[0].type, ir.IndexType):
        return None
    if op.name not in FOLDED and op.name != "affine.apply":
        return None
    args = [const_int(m.get(v, v)) for v in op.operands]
    if None in args:
        return None
    if op.name == "affine.apply":
        amap = ir.AffineMapAttr(op.attributes["map"]).value
        return eval_affine(amap.results[0], args[:amap.n_dims], args[amap.n_dims:])
    return FOLDED[op.name](*args)


def _kind(op):
    """"unit", "load", "store", "value", "view" or "barrier"."""
    if len(op.regions):
        return "value" if op.name == "vector.multi_reduction" else "barrier"
    if _is_vcix(op):
        return "unit" if _unit_of(op) != ANY else "barrier"
    if op.name in LOADS:
        return "load"
    if op.name in STORES:
        return "store"
    if _is_view_op(op):
        return "view"
    return "value" if _is_value(op) else "barrier"


def _runs(ops, stops):
    """The runs of `ops` between those that `stops` says end one."""
    out = [[]]
    for o in ops:
        o = o.operation
        if stops(o):
            out.append([])
        else:
            out[-1].append(o)
    return [run for run in out if run]


def _is_barrier(op):
    return op.has_trait(ir.IsTerminatorTrait) or _kind(op) == "barrier"


def _hides_unit_ops(op):
    """Whether what `op` does to the units' queues is not read here: a loop that drives one, or an op of the
    kernel's own."""
    if len(op.regions):
        return any(_is_vcix(o) for o in walk(op))
    return _is_vcix(op) and _unit_of(op) == ANY


def _attr(op, name, default=None):
    named = {op.attributes[i].name: op.attributes[i].attr for i in range(len(op.attributes))}
    a = named.get(name)
    for cls in (ir.BoolAttr, ir.IntegerAttr, ir.StringAttr):
        if a is not None and isinstance(a, cls):
            return cls(a).value
    return default


def _is_pop(op):
    return op.name.split(".")[-1] == "pop"


def _is_alias(op, core):
    """Whether `op` only names registers another op filled: a cast, a slice, or two halves side by side."""
    if op.name in ALIASES:
        return True
    return op.name == "vector.shuffle" and len(set(op.operands)) == 2 and \
        core.regs(op.results[0]) == sum(core.regs(v) for v in op.operands)


def _takes(op, kind, core):
    """(steps, latency, vtype) of `op`: each step ({slots one register's part takes}, parts), begun the cycle after
    the one before it; the cycles from its last step to a reader; the (element bits, elements) it runs at or None."""
    if kind in ("load", "store"):
        n = core.regs((op.results if kind == "load" else op.operands)[0]) or 1
        return [((kind, "port"), n)], core.load if kind == "load" else 1, None
    vecs = [v for v in list(op.results) + list(op.operands) if isinstance(v.type, ir.VectorType)]
    n = max([core.regs(v) for v in vecs], default=0) or 1
    if kind == "unit":
        unit = _unit_of(op)
        wide = max([_elements(v) for v in vecs], default=0)
        return [((unit,), min(core.slots[unit], n) if unit == "mxu" else 1)], 1, (32, wide) if wide else None
    if not vecs:
        return [], 0, None
    bits = [b for b in (_width(ir.VectorType(v.type).element_type) for v in vecs) if b > 1]
    kind = min(bits or [8]), max(map(_elements, vecs))
    if op.name in ("arith.cmpi", "arith.cmpf"):
        return [(("valu",), n), (("valu",), 1)], core.valu, kind             # then the mask's move out
    if op.name == "arith.select":
        kept = 1 if _folds(producer(op.operands[1]), op) else 0
        return [(("valu",), 1 + kept * n), (("valu",), n)], core.valu, kind  # the mask into v0, what is kept beside it
    if op.name == "vector.multi_reduction":
        return [(("valu",), 1), (("valu",), n)], core.valu, kind
    return [(("valu",), n)], core.valu, kind


def _folds(op, select):
    """Whether `op`, the value `select` takes under its mask, runs as one masked op with it."""
    if op is None or op.name not in MASKED or op.block != select.block or op.results[0] != select.operands[1]:
        return False
    return len(list(op.results[0].uses)) == 1


class _Memory:
    """The accesses so far, and for the next one the earlier ones it must stay after."""

    def __init__(self):
        self.memo, self.roots, self.fresh, self.views = {}, {}, {}, {}
        self.held = {}    # root -> {place: ({two bytes: (last write, reads since)}, writes, reads)}
        self.loose = []   # (op, space, writes) of each access whose buffer another name may share
        self.every = []   # the same of each access

    def _place(self, v):
        """`v` down its view ops to the buffer, as words that are equal for equal views."""
        if v not in self.views:
            p = producer(v)
            if p is None or not _is_view_op(p):
                self.views[v] = v
            elif p.name == PACK_OP:
                self.views[v] = self._place(p.operands[0])
            else:
                attrs = tuple(sorted((p.attributes[i].name, str(p.attributes[i].attr))
                                     for i in range(len(p.attributes))))
                self.views[v] = (p.name, attrs, str(p.results[0].type), self._place(p.operands[0]),
                                 *[self._words(x) for x in list(p.operands)[1:]])
        return self.views[v]

    def _words(self, v):
        terms, c = _linear(v, self.memo)
        return frozenset(terms.items()), c

    def _span(self, op):
        """(buffer, place, first byte, bytes, writes) of an access; place None where its bytes are not known."""
        acc = _access(op)
        if acc is not None:
            base, at, n, writes = acc
            forms = [_linear(v, self.memo) for v in at]
        else:
            writes = op.name in STORES
            base = op.operands[1 if writes else 0]
            vec = ir.VectorType((op.operands[0] if writes else op.results[0]).type)
            n = vec.shape[0] if vec.rank == 1 else None
            amap = ir.AffineMapAttr(op.attributes["map"]).value
            args = [_linear(v, self.memo) for v in list(op.operands)[2 if writes else 1:]]
            forms = [_affine_form(e, args[:amap.n_dims], args[amap.n_dims:]) for e in amap.results]
        layout = strides_and_offset(base.type)
        if n is None or layout is None or None in forms or layout[0][-1] != 1 or any(
                s < 0 for s in layout[0]):
            return base, None, 0, 0, writes
        terms, c = {}, 0
        for (t, k), s in zip(forms, layout[0]):
            c += k * s
            for leaf, q in t.items():
                terms[leaf] = terms.get(leaf, 0) + q * s
        word = _width(ir.MemRefType(base.type).element_type) // 8
        return base, (self._place(base), frozenset((leaf, q * word) for leaf, q in terms.items() if q)), \
            c * word, n * word, writes

    def before(self, i, op):
        """The earlier accesses op `i` must follow; `i` is noted for those after it."""
        base, place, at, size, writes = self._span(op)
        if base not in self.roots:
            self.roots[base] = _root(base)
        root, space, out = self.roots[base], _space(base), set()
        if root not in self.fresh:
            self.fresh[root] = mxu.is_fresh(root)
        if not self.fresh[root]:
            out.update(j for j, s, w in self.every if s == space and (w or writes))
            self.loose.append((i, space, writes))
        else:
            out.update(j for j, s, w in self.loose if s == space and (w or writes))
            places = self.held.setdefault(root, {})
            for other, (_, wrote, read) in places.items():
                if other != place or place is None:
                    out.update(wrote)
                    if writes:
                        out.update(read)
            grains, wrote, read = places.setdefault(place, ({}, [], []))
            if place is not None:
                for g in range(at // 2, (at + size + 1) // 2):
                    last, since = grains.get(g, (None, ()))
                    if last is not None:
                        out.add(last)
                    if writes:
                        out.update(since)
                        grains[g] = (i, ())
                    else:
                        grains[g] = (last, since + (i,))
            (wrote if writes else read).append(i)
        self.every.append((i, space, writes))
        return out


def _affine_form(e, dims, syms):
    """Affine expression `e` over the linear forms of its operands, as one ({leaf: coefficient}, constant), or
    None for one that is not linear."""
    if isinstance(e, ir.AffineConstantExpr):
        return {}, ir.AffineConstantExpr(e).value
    if isinstance(e, ir.AffineDimExpr):
        return dims[ir.AffineDimExpr(e).position]
    if isinstance(e, ir.AffineSymbolExpr):
        return syms[ir.AffineSymbolExpr(e).position]
    if not isinstance(e, (ir.AffineAddExpr, ir.AffineMulExpr)):
        return None
    a, b = _affine_form(e.lhs, dims, syms), _affine_form(e.rhs, dims, syms)
    if a is None or b is None:
        return None
    if isinstance(e, ir.AffineAddExpr):
        terms = dict(a[0])
        for leaf, q in b[0].items():
            terms[leaf] = terms.get(leaf, 0) + q
        return terms, a[1] + b[1]
    if a[0] and b[0]:
        return None
    (terms, c), k = (a, b[1]) if a[0] else (b, a[1])
    return {leaf: q * k for leaf, q in terms.items()}, c * k


def _lines(ops, core):
    """{queue: [(op, what it puts in, or takes: less than 0)]} of the unit ops among `ops`, in order."""
    lines = {}
    for o in ops:
        for q, n in _queued(o, core) if _is_vcix(o) else ():
            lines.setdefault(q, []).append((o, n))
    return lines


def _levels(line):
    return list(itertools.accumulate((n for _, n in line), initial=0))


def _streamed(module, core):
    """The queues that hold something from one run of ops to another: one that every run of `module` leaves as it
    found it, taking no more than it put in, is empty between them."""
    out, blocks = set(), {o.block for o in walk(module.operation) if _is_vcix(o)}
    for block in blocks:
        for ops in _runs(block.operations, _hides_unit_ops):
            for q, line in _lines(ops, core).items():
                levels = _levels(line)
                if levels[-1] or min(levels) < 0:
                    out.add(q)
    return out


class _Queues:
    """The queues a run of unit ops fills and empties -- the matrix unit's rows, by array and half, and the EUP's
    registers: what each holds `now`, the most it may (`room`), and the push each pop waits for. A pop of what was
    pushed before the run waits for none. The room is the machine's; for a queue of `streamed`, what else it holds
    not being known, it is what the order the ops stood in put there: the unit took that with no push waiting for
    a pop behind it.
    And the units' clock, which runs on from one stretch between barriers to the next: the cycle it is, the one each
    unit has taken all it was pushed by, each push's (cycle its first result is there, cycles to its last), and the
    last push of each XLU."""

    def __init__(self, ops, core, streamed=()):
        lines, self.now, self.room, self.fed, self.moves = _lines(ops, core), {}, {}, {}, {}
        self.core, self.clock, self.free, self.ready, self.pushed = core, 0, {}, {}, {}
        holds = {"mxu": core.mxu_entries, "eup": core.eup_holds}
        place = {o: k for k, o in enumerate(ops)}
        for q, line in lines.items():
            for o, n in line:
                self.moves.setdefault(o, []).append((q, n))
            levels = _levels(line)
            self.now[q] = begins = -min(levels)
            self.room[q] = max(max(levels) + begins, 0 if q in streamed else holds[q[0]])
            pushes, taken, k, made = [(o, n) for o, n in line if n > 0], -begins, 0, 0
            for o, n in line:
                if n > 0:
                    continue
                taken -= n
                while k < len(pushes) and made + pushes[k][1] < taken:
                    made, k = made + pushes[k][1], k + 1
                if taken > 0 and k < len(pushes):
                    push, size = pushes[k]
                    if o not in self.fed or place[push] > place[self.fed[o][0]]:
                        self.fed[o] = push, (taken - made) / size

    def push(self, op, at):
        """`op` pushes into its unit at cycle `at`."""
        unit, core = _unit_of(op), self.core
        if unit == "xlu":
            line = unit, _xlu_unit(op)
            takes, spread = _bytes(op.operands[0]) / core.xlu_rate, 0
            late = takes + (core.xlu_fold if _attr(op, "mode") == "reduce" else core.xlu_move)
            self.pushed[line] = op
        elif unit == "eup":
            line, takes, spread = unit, core.regs(op.operands[0]), 0
            late = takes + core.eup
        elif op.name == MxuMatmulOp.OPERATION_NAME:
            line = unit, _attr(op, ARRAY_ATTR, 0)
            takes = spread = core.mxu_cycles(op)
            late = core.mxu_delay
        else:
            return
        begins = max(at, self.free.get(line, 0))
        self.free[line], self.ready[op] = begins + takes, (int(begins + late), spread)

    def there(self, push, far):
        """The cycle the result `far` into what `push` pushed is there."""
        first, spread = self.ready.get(push, (0, 0))
        return first + int(spread * far)

    def passed(self, ops):
        """`ops` have gone: what the queues hold after them, and those _order did not place pushed as they stood."""
        for o in ops:
            for q, n in self.moves.get(o, ()):
                self.now[q] += n
            if _is_vcix(o) and o not in self.ready and not _is_pop(o):
                self.push(o, self.clock)


def _queued(op, core):
    """[(queue, what `op` puts into it, or takes: less than 0)] of an op of the matrix unit's or the EUP's."""
    unit, pop = _unit_of(op), _is_pop(op)
    if unit == "eup":
        return [(("eup",), -core.regs(op.results[0]) if pop else core.regs(op.operands[0]))]
    if unit != "mxu" or not (pop or op.name == MxuMatmulOp.OPERATION_NAME):
        return []
    array = _attr(op, ARRAY_ATTR, 0)
    if pop:
        rows, half = const_int(op.operands[0]), bool(_attr(op, "upper", False))
        return [(("mxu", a, half), -rows) for a in ((array, array + 1) if ADD_ATTR in op.attributes else (array,))]
    return [(("mxu", array, half), _rows(op)) for half in ((False,) if "lower" in op.attributes else (False, True))]


def _rows(op):
    """The rows of its format matmul `op` pushes."""
    return _elements(op.operands[0]) * ROWS_A_WORD.get(_attr(op, "format"), 4)


class _Graph:
    """The ops of a run that take a slot (`work`), what each must follow and by how much, and the values they
    pass. An op that takes none -- address arithmetic, a constant, a cast -- goes with its first user."""

    def __init__(self, ops, core, queues, waits):
        self.ops, self.core, self.queues, self.inside = ops, core, queues, set(ops)
        self.folded = {p for o in ops if o.name == "arith.select" for p in [producer(o.operands[1])] if _folds(p, o)}
        self.work, self.takes, self.at = [], [], {}
        for o in ops:
            k = _kind(o)
            if k == "view" or o.name == "arith.constant" or (k == "value" and self._is_named(o)):
                continue
            took = _takes(o, k, core)
            if took[0]:
                self.at[o] = len(self.work)
                self.work.append(o)
                self.takes.append(took)
        self.named, self.stands = {}, {}
        self.preds = [{} for _ in self.work]
        self.reads = [set() for _ in self.work]
        memory = _Memory()
        for i, o in enumerate(self.work):
            for v in o.operands:
                self.reads[i] |= self.real(v)
                for j in self.makers(v):
                    self._after(i, j, self.takes[j][1])
            if o.name in LOADS or o.name in STORES:
                for j in memory.before(i, o):
                    self._after(i, j, 1)
        masked = [(i, j) for i, o in enumerate(self.work) if o.name == "arith.select"
                  for j in self.makers(o.operands[0]) if self.work[j].name in LOADS]
        self.pop_of, self.due = {}, {}    # pop -> (the push that makes the last of it, how far in); -> its cycle
        self._units()
        self._hold_waits(waits)
        for (i, _), (_, j) in zip(masked, masked[1:]):
            if not self._waits_on(j, i):
                self._after(i, j, 0)     # the next one's mask is read by then: read straight into v0 it is waited for

    def _hold_waits(self, waits):
        """Each op a transfer's wait goes before after all that stood ahead of it, and what else the wait is for
        after that op."""
        soonest = [len(self.work)] * len(self.work)          # the first op after each that follows it
        for i, before in enumerate(self.preds):
            for j in before:
                soonest[j] = min(soonest[j], i)
        for i, o in enumerate(self.work):
            if o not in waits:
                continue
            for j in range(i):
                if soonest[j] > i:
                    self._after(i, j, 0)
                    soonest[j] = i
            for touch in waits[o]:
                if self.at.get(touch, i) != i:
                    self._after(self.at[touch], i, 0)
                    soonest[i] = min(soonest[i], self.at[touch])

    def _is_named(self, op):
        """Whether `op` takes no slot of its own: an alias, or what a select runs under its mask."""
        return op in self.folded or _is_alias(op, self.core)

    def _after(self, i, j, lat):
        if i != j:
            self.preds[i][j] = max(self.preds[i].get(j, 0), lat)

    def _waits_on(self, j, i):
        """Whether op `j` has to follow the earlier op `i`."""
        seen, stack = {j}, [j]
        while stack:
            for k in self.preds[stack.pop()]:
                if k == i:
                    return True
                if k > i and k not in seen:
                    seen.add(k)
                    stack.append(k)
        return False

    def real(self, v):
        """The values whose registers `v` names."""
        if v not in self.named:
            p = producer(v)
            if not self.core.regs(v):
                self.named[v] = frozenset()
            elif p in self.inside and self._is_named(p):
                self.named[v] = frozenset().union(*[self.real(x) for x in p.operands])
            else:
                self.named[v] = frozenset([v])
        return self.named[v]

    def makers(self, v):
        """The work ops `v` comes from: the one that makes it, or through an op that takes no slot those before it."""
        p = producer(v)
        if p is None or p not in self.inside:
            return ()
        if p in self.at:
            return (self.at[p],)
        if p not in self.stands:
            self.stands[p] = tuple({j for x in p.operands for j in self.makers(x)})
        return self.stands[p]

    def _units(self):
        """Each unit's pushes after one another and its pops after one another, an XLU's in one line, a pop after
        the push that makes the last of it."""
        last, pushed = {}, {}
        for i, o in enumerate(self.work):
            if not _is_vcix(o) or _unit_of(o) == "misc":
                continue
            unit, pop = _unit_of(o), _is_pop(o)
            line = (unit, _xlu_unit(o)) if unit == "xlu" else (unit, pop)
            if line in last:
                self._after(i, last[line], 1)
            last[line] = i
            if unit == "xlu" and not pop:
                pushed[line] = i
            elif unit == "xlu" and line in pushed:
                self.pop_of[i] = pushed[line], 0
            elif unit == "xlu":
                self.due[i] = self.queues.there(self.queues.pushed.get(line), 0)
            elif o in self.queues.fed:
                push, far = self.queues.fed[o]
                if push in self.at:
                    self.pop_of[i] = self.at[push], far
                else:
                    self.due[i] = self.queues.there(push, far)
            if i in self.pop_of:
                self._after(i, self.pop_of[i][0], 1)


def _schedule(ops, core, queues, waits):
    """`ops`, a run between two barriers, moved into the order _order finds."""
    graph = _Graph(ops, core, queues, waits)
    placed, out = set(), []

    def place(o):
        stack = [(o, False)]
        while stack:
            x, ready = stack.pop()
            if x in placed:
                continue
            if ready:
                placed.add(x)
                out.append(x)
                continue
            stack.append((x, True))
            for v in x.operands:
                p = producer(v)
                if p is not None and p in graph.inside and p not in placed:
                    stack.append((p, False))

    order = _order(graph, core)
    with ir.InsertionPoint(ops[0]), ops[0].location:
        mark = producer(const_index(0))
    for o in [graph.work[i] for i in order] + ops:
        place(o)
    for o in out:
        o.move_before(mark)
    mark.erase()


def _movers(graph):
    """Which work ops only carry data between the scratchpad and the cross-lane or the matrix unit: a push of what
    was loaded, that load, and a pop that is only stored, with its store. They hold registers for a few cycles, so
    they may go far ahead."""
    n, work = len(graph.work), graph.work
    readers = [set() for _ in range(n)]
    makers = [{j for v in o.operands for j in graph.makers(v)} for o in work]
    for i in range(n):
        for j in makers[i]:
            readers[j].add(i)
    unit = [_unit_of(o) if _is_vcix(o) else None for o in work]
    push = [u in ("mxu", "xlu") and not _is_pop(o) for u, o in zip(unit, work)]
    out = [False] * n
    for i, o in enumerate(work):
        if push[i] and all(work[j].name in LOADS and all(push[k] for k in readers[j]) for j in makers[i]):
            out[i] = True
            for j in makers[i]:
                out[j] = True
        elif unit[i] == "xlu" and _is_pop(o) and readers[i] and all(
                work[k].name in STORES and makers[k] == {i} for k in readers[i]):
            out[i] = True
            for k in readers[i]:
                out[k] = True
    return out


def _ranks(graph):
    """Each work op's place in the order to go by: as it stood, but a load, and what only widens loads, right
    before the first op that waits on it, so its registers are held no longer than they are used."""
    n, regs = len(graph.work), graph.core.regs
    rank, count, late = [None] * n, 0, [False] * n
    for i, o in enumerate(graph.work):
        makers = {j for v in o.operands for j in graph.makers(v)}
        late[i] = o.name in LOADS or (_kind(o) == "value" and all(late[j] for j in makers) and
                                      sum(map(regs, o.results)) > sum(map(regs, graph.reads[i])))
    for i in [i for i in range(n) if not late[i]] + list(range(n)):
        stack = [(i, False)]
        while stack:
            x, ready = stack.pop()
            if rank[x] is not None:
                continue
            if ready:
                rank[x], count = count, count + 1
                continue
            stack.append((x, True))
            stack.extend((j, False) for j in sorted(graph.preds[x], reverse=True) if rank[j] is None)
    return rank


def _order(graph, core):
    """The work ops in the order the core is through with soonest, each picked as the core would then issue it: in
    the order written, a register's part a slot, a step the cycle after the one before it, one vtype a cycle, and
    nothing of the vector ALU's in a cycle behind a load, whose result it would wait for in its slot."""
    n, takes, work = len(graph.work), graph.takes, graph.work
    succs, left = [[] for _ in range(n)], [len(p) for p in graph.preds]
    for i, ps in enumerate(graph.preds):
        for j, lat in ps.items():
            succs[j].append((i, lat))
    makes = [[r for r in o.results if core.regs(r)] for o in work]
    size, uses = {}, {}
    for i in range(n):
        for v in list(graph.reads[i]) + makes[i]:
            size[v] = _group(core.regs(v))
        for v in graph.reads[i]:
            uses[v] = uses.get(v, 0) + 1
    made = {r for rs in makes for r in rs}
    for o in graph.ops:
        for r in o.results:
            if core.regs(r) and any(u.owner not in graph.inside for u in r.uses):
                for v in graph.real(r):
                    uses[v] = uses.get(v, 0) + 1
    for v in [v for v in uses if v not in made]:
        if any(u.owner not in graph.inside for u in v.uses):
            uses[v] += 1
    live = sum(size.get(v, 0) for v in uses if v not in made)
    rank, mover = _ranks(graph), _movers(graph)
    spare = max(size.values(), default=0)           # an op at its turn finds room for the widest value there is
    at_rank = sorted(range(n), key=rank.__getitem__)
    unit = [_unit_of(o) if _is_vcix(o) else None for o in work]
    is_load = [o.name in LOADS for o in work]
    ready, due, done = sorted(rank[i] for i in range(n) if not left[i]), [graph.due.get(i, 0) for i in range(n)], [False] * n
    queues = graph.queues
    first, t, cap, vtype, behind, out = 0, queues.clock, dict(core.slots), None, False, []
    held, moves = dict(queues.now), [queues.moves.get(o, ()) for o in work]

    def grows(i):
        """The registers live once op `i` went, more than before it."""
        return sum(size[v] for v in makes[i] if uses.get(v)) - sum(size[v] for v in graph.reads[i] if uses[v] == 1)

    def soon(i, depth=SOON):
        """Whether push `i` waits on nothing but loads and no more than `depth` pushes that do the same."""
        return all(done[j] or (mover[j] and (is_load[j] or depth and soon(j, depth - 1))) for j in graph.preds[i])

    def allowed(r, i, claimed):
        """(whether op `i` may go now by what is live and the units' queues, the registers it lacks)."""
        if r > first + (AHEAD if mover[i] else WINDOW):
            return False, 0
        if mover[i] and is_load[i] and r > first and not any(soon(k) for k, _ in succs[i] if mover[k]):
            return False, 0
        if any(k > 0 and held[q] + k > queues.room[q] for q, k in moves[i]):
            return False, 0
        more = grows(i)
        lacks = live + more - LIMIT + (0 if mover[i] else spare + claimed)
        return more <= 0 or lacks <= 0 or r == first, more if more > 0 else 0

    while len(out) < n:
        best, claim, wait = None, 0, None
        for r in ready:
            i = at_rank[r]
            if r > first + AHEAD:
                break
            ok, lacks = allowed(r, i, claim)
            if not ok:
                if lacks and mover[i] and unit[i] == "xlu" and due[i] <= t:
                    claim = max(claim, lacks)
                continue
            steps, _, kind = takes[i]
            slots, parts = steps[0]
            at = due[i]
            if at <= t and ((kind and vtype and kind != vtype) or min(cap[s] for s in slots) < 1 or
                            (behind and slots[0] == "valu")):
                at = t + 1
            if at > t:
                if wait is None or (at, r) < wait:
                    wait = at, r
                continue
            whole = len(steps) == 1 and min(cap[s] for s in slots) >= parts
            key = (3 if is_load[i] else 0 if whole and slots[0] != "store" else 1 if slots[0] == "store" else 2), r
            if best is None or key < best:
                best = key
                if key[0] == 0:
                    break
        if best is None and wait is not None:
            t, cap, vtype, behind = max(t + 1, wait[0]), dict(core.slots), None, False
            continue
        r = best[1]
        i = at_rank[r]
        ready.pop(bisect.bisect_left(ready, r))
        steps, lat, kind = takes[i]
        begin = None
        for slots, parts in steps:
            if begin is not None and t <= begin:
                t, cap, behind = begin + 1, dict(core.slots), False
            begin = None
            while parts:
                k = min(parts, *(cap[s] for s in slots), cap["issue"])
                if k < 1:
                    t, cap, behind = t + 1, dict(core.slots), False
                    continue
                begin = t if begin is None else begin
                for s in slots + ("issue",):
                    cap[s] -= k
                parts -= k
        vtype, behind = kind or vtype, behind or is_load[i]
        live += grows(i)
        for v in graph.reads[i]:
            uses[v] -= 1
        for q, k in moves[i]:
            held[q] += k
        if unit[i] and not _is_pop(work[i]):
            queues.push(work[i], t)
        done[i] = True
        out.append(i)
        for s, lat in succs[i]:
            at = begin + lat
            if s in graph.pop_of and graph.pop_of[s][0] == i:
                at = queues.there(work[i], graph.pop_of[s][1])
            due[s] = max(due[s], at)
            left[s] -= 1
            if not left[s]:
                bisect.insort(ready, rank[s])
        while first < n and done[at_rank[first]]:
            first += 1
    queues.clock = t + 1
    return out
