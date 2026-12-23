"""pytorchsim-verify-transfer-hazards: no access races a transfer in flight. Run once the scratchpad
buffers are placed (after materialize-spad-buffers), so buffers that share a global are one buffer here.

In program order, a transfer is in flight from its issue to the wait on its semaphore. While it is:
  - a load (the DMA writes its tile): nothing reads or writes the bytes it lands in;
  - a store (the DMA reads its tile): nothing writes the bytes it reads;
  - no other transfer whose bytes meet it is in flight unless both are stores;
  - its wait names its buffer among the wait's landing buffers (what the unit scheduler keeps
    the buffer's accesses behind);
every transfer is waited before the function returns, and each wait's amount is the elements the
transfers on its semaphore signalled since its last wait (none signalled: a wait that never ends). Bytes are one lane's, from the global's
start: the DMA's own walk (the target's sram_footprints) and each access's indices
(verify_spad_containment's spans); an access whose bytes are not static is taken to reach the whole
buffer. A loop of two trips or more holding a transfer or a wait is walked twice, so a hazard across its
trips is seen; a semaphore no wait of the loop takes then holds what its other trips signal too.
The functional run moves data synchronously and does nothing at a wait, so it cannot see these.
A loop of no trips is not walked. Not checked: both arms of a branch are walked as if run one after the
other (a wait in one arm counts for the other), and the amount a semaphore holds after a branch that
signals or waits it is not known; DRAM is not compared (an async store and a later load of the same DRAM)."""

from ...dialect.pytorchsim import TransferOp, WaitOp, effects_on, operand_number, view_root
from ..utils.bank_layout import in_scratchpad
from ..utils.ir_utils import elem_bytes, funcs, is_get_global, op_of, producer, trip_count, walk
from .. import pass_name
from . import verify_spad_containment as containment

NAME = pass_name(__name__)

_ALL = (float("-inf"), float("inf"))
_LOOPS = ("affine.for", "scf.for", "scf.while")


class TransferHazard(Exception):
    """An access or a transfer meets the bytes of a transfer still in flight, or a transfer is never
    waited: a compile error, as the timing and the functional run would both miss it."""


def run(module, *, vectorlane, subtarget=None, log=None, checked=True, **_):
    if not checked:
        return module
    footprints = containment._dma_footprints(subtarget)
    found, counts = [], {"transfers": 0, "waits": 0, "accesses": 0, "whole": 0}
    for func in funcs(module):
        _Walk(func, vectorlane, footprints, found, counts).run()
    if log is not None:
        log(f"[lower] {NAME}: {counts['transfers']} transfer(s), {counts['waits']} wait(s), "
            f"{counts['accesses']} access(es) checked ({counts['whole']} taken whole), "
            f"{len(found)} hazard(s)")
    if found:
        raise TransferHazard(f"{len(found)} hazard(s) with a transfer in flight. First: {found[0][:2000]}")
    return module


def _key(v):
    """The buffer `v` is a view of: its global's name once placed, else the root value."""
    root = view_root(v)
    o = producer(root)
    if is_get_global(o):
        from mlir.ir import FlatSymbolRefAttr
        return FlatSymbolRefAttr(op_of(o).attributes["name"]).value
    return root


def _const(v):
    from mlir.ir import IntegerAttr
    o = producer(v)
    if o is None or o.name != "arith.constant":
        return None
    try:
        return IntegerAttr(o.attributes["value"]).value
    except ValueError:
        return None


def _moved(tx):
    from ...dialect.pytorchsim import moved_shape
    n = 1
    for d in moved_shape(tx):
        n *= d
    return n


def _meet(a, b):
    return a[0] < b[1] and b[0] < a[1]


class _Walk:
    def __init__(self, func, lanes, footprints, found, counts):
        self.func = func
        self.lanes = lanes
        self.footprints = footprints
        self.known = containment._Ranges(func)
        self.found = found
        self.counts = counts
        self.flight = {}     # semaphore -> [(transfer, is_load, [(key, bytes)])]
        self.moved = {}      # semaphore -> elements signalled since its last wait

    def run(self):
        self._block(self.func.operation.regions[0].blocks[0])
        for sem, txs in self.flight.items():
            for tx, _, _ in txs:
                self.found.append(f"never waited (semaphore {sem}): {tx}")

    def _block(self, block):
        for op in [o.operation for o in block.operations]:
            self._op(op)

    def _op(self, op):
        if op.name == TransferOp.OPERATION_NAME:
            self._issue(op)
        elif op.name == WaitOp.OPERATION_NAME:
            self._wait(op)
        elif len(op.regions):
            holds = any(o.name in (TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME) for o in walk(op))
            loop = op.name in _LOOPS
            trips = trip_count(op) if loop else 1
            if loop and trips == 0:
                return
            if holds and not loop:
                # a branch: which arm runs is not known here, so a semaphore an arm signals or waits holds
                # an unknown amount after it (not checked)
                touched = {_const(o.operands[operand_number(o, "sem")] if o.name == TransferOp.OPERATION_NAME
                                  else o.operands[0])
                           for o in walk(op) if o.name in (TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME)}
                self._regions(op)
                for sem in touched:
                    self.moved[sem] = None
            elif not holds or trips is not None and trips <= 1:
                self._regions(op)
            else:
                # two trips: what one trip leaves in flight meets the next; then each semaphore no wait
                # of the loop takes holds what the other trips signal too (unknown: not checked)
                waited = {_const(o.operands[0]) for o in walk(op) if o.name == WaitOp.OPERATION_NAME}
                self._regions(op)
                first = dict(self.moved)
                self._regions(op)
                for sem, n in list(self.moved.items()):
                    if sem in waited or n is None:
                        continue
                    step = n - (first.get(sem) or 0)
                    self.moved[sem] = None if trips is None else n + (trips - 2) * step
        else:
            self._access(op)

    def _regions(self, op):
        for r in op.regions:
            for b in r.blocks:
                self._block(b)

    def _bytes(self, v, span):
        if span is None:
            self.counts["whole"] += 1
            return _ALL
        n = elem_bytes(containment._elem(v))
        return span[0] * n, span[1] * n

    def _reach(self, tx):
        if self.footprints is None:
            got = [(tx.operands[operand_number(tx, "sram")], None)]
        else:
            got = self.footprints(tx, self.lanes, self.known.of)
        return [(_key(v), self._bytes(v, span)) for v, span in got if in_scratchpad(v.type)]

    def _issue(self, tx):
        from mlir.ir import BoolAttr
        self.counts["transfers"] += 1
        load = "load" in str(tx.attributes["direction"])
        reach = self._reach(tx)
        for sem, txs in self.flight.items():
            for other, other_load, other_reach in txs:
                if (load or other_load) and any(
                        k == ok and _meet(b, ob) for k, b in reach for ok, ob in other_reach):
                    self.found.append(f"{tx} meets transfer in flight on semaphore {sem}: {other}")
        is_async = "async" in tx.attributes and BoolAttr(tx.attributes["async"]).value
        if not is_async:
            return
        sem = _const(tx.operands[operand_number(tx, "sem")])
        if sem is None:
            self.found.append(f"its semaphore is not a constant: {tx}")
            return
        self.flight.setdefault(sem, []).append((tx, load, reach))
        got = self.moved.get(sem, 0)
        self.moved[sem] = None if got is None else got + _moved(tx)

    def _wait(self, op):
        self.counts["waits"] += 1
        sem = _const(op.operands[0])
        if sem is None:
            self.found.append(f"its semaphore is not a constant: {op}")
            return
        landing = {_key(v) for v in list(op.operands)[2:]}
        signalled, amount = self.moved.pop(sem, 0), _const(op.operands[1])
        if signalled is None:
            pass
        elif not signalled:
            self.found.append(f"wait on semaphore {sem} with nothing in flight: {op}")
        elif amount != signalled:
            self.found.append(f"wait on semaphore {sem} for {amount} elements, {signalled} signalled: {op}")
        for tx, _, reach in self.flight.pop(sem, []):
            for k, _ in reach:
                if k not in landing:
                    self.found.append(f"wait on semaphore {sem} does not name buffer {k} of {tx}")

    def _access(self, op):
        got = containment._accesses(op, self.known, self.footprints, self.lanes)
        for what, v, span in got:
            if what == "view":
                continue
            self.counts["accesses"] += 1
            eff = effects_on(op, v)
            writes = "write" in eff or "unknown" in eff
            reads = "read" in eff or "unknown" in eff
            k, b = _key(v), self._bytes(v, span)
            for sem, txs in self.flight.items():
                for tx, load, reach in txs:
                    if not (load and (reads or writes) or writes):
                        continue
                    if any(k == tk and _meet(b, tb) for tk, tb in reach):
                        self.found.append(
                            f"{'write' if writes else 'read'} of {k} meets "
                            f"{'load' if load else 'store'} in flight on semaphore {sem}: {op} / {tx}")
