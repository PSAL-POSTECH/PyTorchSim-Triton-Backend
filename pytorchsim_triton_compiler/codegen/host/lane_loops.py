"""convert-lane-loops: the machine runs every vector op in all of its lanes at once, each lane on the values of
its own bank; the host runs them one lane after the other. Each run of consecutive vector ops that no scalar
side effect (a copy loop, a record write, a scalar access) interrupts becomes one `scf.for` over the lanes,
marked LANE, its values that outlive the run kept per lane in module globals (slots). A loop that holds such
an interruption keeps its shape, its vector iter_args and results living in slots; a vector that depends on no
lane value is shared by every lane. The lanes are independent between two interruptions, which is what the
cross-lane units (kept out of this codegen) would otherwise break."""
from mlir.dialects import arith, memref, scf
from mlir.ir import (
    DenseElementsAttr, FloatAttr, FloatType, IndexType, InsertionPoint, IntegerAttr, IntegerType, MemRefType, Operation,
    RankedTensorType, StringAttr, TypeAttr, UnitAttr, VectorType)

from ...passes import pass_name
from ...passes.utils.ir_utils import clone_ops, funcs, walk
from . import spad

NAME = pass_name(__name__)
LANE = "pytorchsim.lane"
"""The attribute of the loop over the lanes: its induction variable is the lane the ops inside run in."""
HOST = "pytorchsim.host_vector"
"""The attribute of a vector op that works on the host's memory whole (semantic_ops' dot): no lane runs it."""

_PURE_PREFIXES = ("arith.", "math.", "index.")
_PURE = {
    "affine.apply", "memref.get_global", "memref.reinterpret_cast", "memref.subview", "memref.collapse_shape",
    "memref.expand_shape", "memref.cast", "memref.extract_aligned_pointer_as_index", "memref.view", "memref.dim",
    "pytorchsim.bank_view", "pytorchsim.program_id", "builtin.unrealized_conversion_cast",
    "pytorchsim_tpu.vpu.packed_view"}
_NOT_PURE_VECTOR = {"vector.load", "vector.store", "vector.transfer_read", "vector.transfer_write",
                    "vector.maskedload", "vector.maskedstore", "vector.gather", "vector.scatter",
                    "vector.expandload", "vector.compressstore", "vector.print"}
_LOOPS = ("scf.for", "affine.for")
_TERMINATORS = ("scf.yield", "affine.yield")


def _is_vector(ty):
    try:
        VectorType(ty)
        return True
    except (TypeError, ValueError):
        return False


def _pure(op):
    n = op.name
    return n.startswith(_PURE_PREFIXES) or n in _PURE or (n.startswith("vector.") and n not in _NOT_PURE_VECTOR)


def _vectors(op, which):
    return [v for v in (op.operands if which == "in" else op.results) if _is_vector(v.type)]


def _parent(op):
    p = op.parent
    return None if p is None else getattr(p, "operation", p)


def _within(op, ops):
    """Whether `op` is one of `ops` or sits inside one."""
    while op is not None:
        if any(op == o for o in ops):
            return True
        op = _parent(op)
    return False


class _Kinds:
    """What each op of a function is to the lanes: TRANSPARENT (scalar and pure: it stays where it is),
    INVARIANT (a vector no lane makes: shared), LANE, MIXED (a loop or branch that holds a barrier and a lane op),
    or BARRIER (anything else)."""

    def __init__(self, func):
        self.inv = set()
        self.kind = {}
        for o in walk(func):
            if not o.regions or not len(o.regions[0].blocks):
                self._leaf(o)
        for o in reversed(walk(func)):
            if o.regions and len(o.regions[0].blocks):
                self._region(o)

    def _leaf(self, o):
        if o.name in _TERMINATORS or o.name in ("func.return", "scf.condition"):
            self.kind[o] = "TERMINATOR"
            return
        vin, vout = _vectors(o, "in"), _vectors(o, "out")
        if HOST in o.attributes:
            self.kind[o] = "BARRIER"
        elif _pure(o):
            if not vin and not vout:
                self.kind[o] = "TRANSPARENT"
            elif all(v in self.inv for v in vin):
                self.inv.update(vout)
                self.kind[o] = "INVARIANT"
            else:
                self.kind[o] = "LANE"
        else:
            self.kind[o] = "LANE" if (vin or vout) else "BARRIER"

    def _region(self, o):
        inner = [x for x in walk(o) if self.kind.get(x) not in (None, "TERMINATOR")]
        lanes = any(self.kind[x] in ("LANE", "MIXED") for x in inner)
        barrier = any(self.kind[x] in ("BARRIER", "MIXED") for x in inner)
        self.kind[o] = ("BARRIER" if not lanes else "MIXED" if barrier else "LANE")

    def of(self, o):
        return self.kind[o]

    def invariant(self, v):
        return v in self.inv


class _Slots:
    def __init__(self, module, lanes):
        self.module, self.lanes, self.n = module, lanes, 0

    def new(self, ty):
        name = f"__pytorchsim_lane_slot{self.n}"
        self.n += 1
        mt = MemRefType.get([self.lanes], ty)
        with InsertionPoint.at_block_begin(self.module.operation.regions[0].blocks[0]):
            Operation.create("memref.global", results=[], operands=[], attributes={
                "sym_name": StringAttr.get(name), "sym_visibility": StringAttr.get("private"),
                "type": TypeAttr.get(mt), "initial_value": UnitAttr.get()})
        return name, mt

    def load(self, slot, lane):
        name, mt = slot
        return memref.LoadOp(memref.GetGlobalOp(mt, name).result, [lane]).result

    def store(self, slot, lane, value):
        name, mt = slot
        memref.StoreOp(value, memref.GetGlobalOp(mt, name).result, [lane])


def _zeros(ty):
    vt = VectorType(ty)
    elem = vt.element_type
    zero = IntegerAttr.get(elem, 0) if isinstance(elem, IntegerType) else FloatAttr.get(elem, 0.0)
    return arith.ConstantOp(ty, DenseElementsAttr.get_splat(vt, zero)).result


class _Pass:
    def __init__(self, module, lanes):
        self.module, self.lanes = module, lanes
        self.slots = _Slots(module, lanes)
        self.home = {}
        self.erase = []

    def run(self):
        for f in funcs(self.module):
            self.kinds = _Kinds(f.operation)
            self.block(f.regions[0].blocks[0])
        for o in reversed(self.erase):
            for r in o.results:
                if any(True for _ in r.uses):
                    raise RuntimeError(f"{NAME}: {r.type} result of an op the lane loops replaced is still read: {o}")
            o.erase()

    # one block's ops: runs of lane ops, and the ops between them
    def block(self, block):
        run = []
        for o in [x.operation for x in block.operations]:
            k = self.kinds.of(o)
            if k == "LANE":
                run.append(o)
                continue
            if k in ("TRANSPARENT", "INVARIANT", "TERMINATOR"):
                continue
            self.flush(run)
            run = []
            if k == "MIXED":
                self.mixed(o)
        self.flush(run)

    def flush(self, run):
        if run:
            self.lane_loop(run)

    def value_in(self, v, lane, loaded):
        """`v` as the lane's own value: shared when invariant, else read from its slot (once per loop)."""
        if self.kinds.invariant(v) or not _is_vector(v.type):
            return v
        if v not in loaded:
            if v not in self.home:
                raise RuntimeError(f"{NAME}: a lane value with no home is read by a later run: {v}")
            loaded[v] = self.slots.load(self.home[v], lane)
        return loaded[v]

    def lane_loop(self, run):
        inner = [x for o in run for x in [o] + walk(o)]
        results = {r for x in inner for r in x.results}
        args = {a for x in inner for reg in x.regions for blk in reg.blocks for a in blk.arguments}
        outside = []
        for x in inner:
            for v in x.operands:
                if _is_vector(v.type) and v not in results and v not in args and not self.kinds.invariant(v) \
                        and v not in outside:
                    outside.append(v)
        with InsertionPoint.after(run[-1]):
            loop = scf.ForOp(spad.cst(0), spad.cst(self.lanes), spad.cst(1))
        loop.operation.attributes[LANE] = UnitAttr.get()
        with InsertionPoint(loop.body):
            lane = loop.induction_variable
            mapping = {}
            loaded = {}
            for v in outside:
                mapping[v] = self.value_in(v, lane, loaded)
            clone_ops(run, mapping, InsertionPoint(loop.body))
            for o in run:
                for r in o.results:
                    if not any(not _within(_parent_of_use(u), run) for u in r.uses):
                        continue
                    if not _is_vector(r.type):
                        raise NotImplementedError(f"{NAME}: a scalar made inside a lane run is read outside it: {o}")
                    if r not in self.home:
                        self.home[r] = self.slots.new(r.type)
                    self.slots.store(self.home[r], lane, mapping[r])
            scf.YieldOp([])
        self.erase.extend(run)

    def copy(self, slot_value, value, ip):
        """One lane loop, at `ip`, storing `value` (as the lane's own) in the slot `slot_value`."""
        with ip:
            loop = scf.ForOp(spad.cst(0), spad.cst(self.lanes), spad.cst(1))
            loop.operation.attributes[LANE] = UnitAttr.get()
            with InsertionPoint(loop.body):
                lane = loop.induction_variable
                self.slots.store(slot_value, lane, self.value_in(value, lane, {}))
                scf.YieldOp([])

    # a loop or a branch with a barrier inside
    def mixed(self, o):
        if o.name in _LOOPS:
            self.loop(o)
        elif o.name in ("scf.if", "affine.if"):
            self.branch(o)
        elif o.name == "scf.while":
            self.loop_while(o)
        else:
            raise NotImplementedError(f"{NAME}: {o.name} holds both vector ops and scalar side effects")

    def loop(self, o):
        body = o.regions[0].blocks[0]
        term = [x.operation for x in body.operations][-1]
        first = len(o.operands) - len(o.results)
        homes = []
        for k, r in enumerate(o.results):
            if not _is_vector(r.type):
                continue
            slot = self.slots.new(r.type)
            init = o.operands[first + k]
            self.copy(slot, init, InsertionPoint(o))
            with InsertionPoint(o):
                o.operands[first + k] = _zeros(r.type)
            self.home[body.arguments[1 + k]] = slot
            self.home[r] = slot
            homes.append((k, slot, term.operands[k]))
        self.block(body)
        for k, slot, yielded in homes:
            self.copy(slot, yielded, InsertionPoint(term))
            term.operands[k] = body.arguments[1 + k]

    def loop_while(self, o):
        """A while that carries scalars only: each of its two regions' ops by the same runs."""
        if any(not isinstance(v.type, (IntegerType, FloatType, IndexType)) for v in list(o.operands) + list(o.results)):
            raise NotImplementedError(f"{NAME}: scf.while carries a vector or a buffer")
        for reg in o.regions:
            self.block(reg.blocks[0])

    def branch(self, o):
        homes = []
        for k, r in enumerate(o.results):
            if _is_vector(r.type):
                slot = self.slots.new(r.type)
                self.home[r] = slot
                homes.append((k, slot))
        for reg in o.regions:
            if not len(reg.blocks):
                continue
            blk = reg.blocks[0]
            term = [x.operation for x in blk.operations][-1]
            self.block(blk)
            for k, slot in homes:
                self.copy(slot, term.operands[k], InsertionPoint(term))
                with InsertionPoint(term):
                    term.operands[k] = _zeros(term.operands[k].type)


def _parent_of_use(use):
    return getattr(use.owner, "operation", use.owner)


def run(module, vectorlane=None, **_):
    """Every run of vector ops a scalar side effect does not interrupt as a loop over `vectorlane` lanes."""
    if vectorlane is None:
        raise ValueError(f"{NAME} needs the lane count: pass vectorlane=machine.VECTORLANE_SIZE.")
    _Pass(module, vectorlane).run()
