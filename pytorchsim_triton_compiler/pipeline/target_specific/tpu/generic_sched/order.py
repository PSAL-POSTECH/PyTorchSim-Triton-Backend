"""order: which ops of a block keep their program order, and why. Two ops keep it only when one reads the other's
result, or both touch one resource in modes that do not commute; an op whose effects cannot be known keeps it against
every op that touches anything.

What an op touches (Effects.touches) is what it states through MLIR's memory-effects interface (the dialect's
effects_list) and, for a unit's op, the cells its unit's declaration names -- never what the op is called:

  memory              a buffer (by its root) and, where a range reader can tell, the bytes of it; reads commute
  a unit's cell       (unit, cell): the unit's own address space, one use at a time (scheduler.UNIT_OPTIONAL "cells");
                      which push a pop takes from is the Steps' (Sched.pair)
  a semaphore         by its constant. An op that writes it and does not read it signals: signals commute (a wait
                      takes them in any completion order); an op that does both waits: alone
  a runtime record    by its id; reads commute
  everything          an op of unknown effects: one that states nothing, or an effect on what the scheduler does not
                      know. That no declaration of the run names a unit's op is no reason: one that states it touches
                      nothing touches nothing

A wait touches no memory of its own: it is the completion of the transfers signalled on its semaphore since the wait
before it, so it takes their accesses, with their ranges (Order.graph). Where they all began before the block, it keeps
its order with the ops behind it alone: it may come as early as in the block's first place.

Names appear in the range readers alone (Effects.spans): a reader narrows an access to its bytes, and an op none reads
is the whole buffer's.

Only the edge from a transfer to the wait that takes it is a COMPLETION (it carries the transfer's time); every other
edge is order. A transfer no wait of the block takes completes at each op that depends on it."""

from collections import defaultdict, namedtuple

from .....dialect.pytorchsim import TRANSFER_OPS, native, ops_named
from . import lanes

MEMORY, SEMAPHORE, IN_FLIGHT = "", "pytorchsim::Semaphore", "pytorchsim::InFlight"
RECORD, UNIT_STATE = "pytorchsim::RuntimeAttribute", "pytorchsim::UnitState"
UNIT = "unit"                                       # the family (UNIT, unit) of a unit's cells
READ, SIGNAL, ALONE = 0, 1, 2                       # BlockGraph::Mode: READ-READ and SIGNAL-SIGNAL commute
TRANSFER = "pytorchsim.transfer"
ANY = "any buffer"                                  # the root of an access whose buffer no operand names
STATE_CELL = "state"                                # the one cell of a unit that declares none
RECORD_KEYS = ("runtime_attribute", "id")           # a gather's name of its record; a record's own

Access = namedtuple("Access", "root span writes lanes", defaults=(None,))
# span: (line, first byte, bytes) (native Spans), None: the whole buffer; lanes: the tile's, as bits, None: every one


def cells_of(unit, op, role, c):
    """The cells of `unit`, a declaration, that its `op` of `role` uses (scheduler.UNIT_OPTIONAL "cells"), those of the
    unit it is for ("instance")."""
    cells, of = unit["cells"], unit["instance"]
    if cells is None:
        return (STATE_CELL,)
    cells, k = cells(op, role, c) if callable(cells) else cells[role], of(op, c) if of else None
    return cells if k is None else tuple((cell, k) for cell in cells)


class Touch:
    """What one op touches. unknown: why its effects cannot be known, else None; mem: its Accesses; keyed:
    [(family, key, mode)], key None: every key of the family; signals: [(semaphore or None, the Accesses in flight
    until its wait)]; waits: the semaphores it waits on, None for one a loop hands on; life: "first" / "last" for an op
    that only begins / ends buffers' lives; quiet: nothing it does is an instruction's work (Effects.touches)."""
    __slots__ = ("unknown", "mem", "keyed", "signals", "waits", "life", "quiet")

    def __init__(self):
        self.unknown, self.mem, self.keyed, self.signals, self.waits = None, [], [], [], []
        self.life, self.quiet = None, False

    @property
    def nothing(self):
        return self.unknown is None and not self.mem and not self.keyed

    def stated(self, family):
        return any(k[0] == family for k in self.keyed)

    def whole(self):
        """This Touch with its buffers whole."""
        def all_of(mem):
            return [a if a.span is None and a.lanes is None else a._replace(span=None, lanes=None) for a in mem]
        t = Touch()
        t.unknown, t.life, t.quiet, t.keyed, t.waits = self.unknown, self.life, self.quiet, self.keyed, self.waits
        t.mem, t.signals = all_of(self.mem), [(k, all_of(mem)) for k, mem in self.signals]
        return t


def apart(a, b):
    """Whether two spans of one buffer share no byte: both known, on one line."""
    return a is not None and b is not None and a[0] == b[0] and (a[1] + a[2] <= b[1] or b[1] + b[2] <= a[1])


def lanes_apart(a, b):
    """Whether two accesses of one buffer are of no common lane."""
    return a.lanes is not None and b.lanes is not None and not a.lanes & b.lanes


def merged(touches):
    """One Touch for several, their buffers whole (accesses of different trips are not told apart)."""
    out, roots, keyed = Touch(), {}, {}
    for t in touches:
        out.unknown = out.unknown or t.unknown
        for a in t.mem:
            roots[(a.root, a.writes)] = Access(a.root, None, a.writes)
        for family, key, mode in t.keyed:
            old = keyed.get((family, key), mode)
            keyed[(family, key)] = mode if mode == old else ALONE
        out.signals += [(k, [Access(a.root, None, a.writes) for a in mem]) for k, mem in t.signals]
        out.waits += [k for k in t.waits if k not in out.waits]
    out.mem = list(roots.values())
    out.keyed = [(family, key, mode) for (family, key), mode in keyed.items()]
    return out


class Effects:
    """The effect query. `sched`: the scheduler.Sched whose declarations and alias facts it reads.
    While `kept`, an op is read once: `ranged`: the units that keep program order -> {op: own(op) with its ranges};
    `around`: {region op: its touches()}; `memo`: the linear forms read (ir_view._linear)."""

    def __init__(self, sched):
        from .....dialect.pytorchsim import effects_list
        from .....support.tts_access import is_buffer
        self.s, self.effects_list, self.is_buffer = sched, effects_list, is_buffer
        self.kept = None        # op -> whole(op); None: not kept, as ops are made and erased and a new one may be
                                # taken for one gone
        self.alike = {}         # (Sched.forms' number, Sched.serial) -> the Touch of every op of that form (own)
        self.around = {}        # region op -> its touches(), while `kept`
        self.roots = {}         # buffer value -> its root, while `kept`
        self.senders = {}       # function -> its ops that signal, while `kept`: ops move, and none is made or erased
        self.parted = {}        # the root of each tile that transfers move by lanes -> its lanes
        self.by_lane = {}       # integer value -> what it is in each lane (lanes.py)

    # ---- what an op touches --------------------------------------------------------------------
    def touches(self, op, spans=None, form=None):
        """The Touch of `op`; a region op's is its own effects and those of every op under it, the buffers whole,
        those allocated under it left out. `spans`: the native Spans of the block; `form`: the op's number
        in Sched.forms, where the caller has it."""
        form = self.s.forms.get(op) if form is None else form
        alike = self.alike.get((form, self.s.serial))
        if alike is not None:
            return alike
        if not len(op.regions):
            own = self.own(op, native().Spans() if spans is None else spans, form)
            if self.kept is not None and op not in self.kept:
                self.kept[op] = own.whole()
            return own
        got = self.around.get(op) if self.kept is not None else None
        if got is not None:
            return got
        touches, made = [self.whole(op)], set()
        for x in [o.operation for region in op.regions for b in region.blocks for o in b.operations]:
            t = self.touches(x) if len(x.regions) else self.whole(x)
            if t.life == "first":
                made.update(x.results)
            if not t.nothing or t.waits or t.signals:
                touches.append(t)
        got = merged(touches)
        got.mem = [a for a in got.mem if a.root not in made]
        got.keyed = list(dict.fromkeys((f, None if f[0] == UNIT else k, m) for f, k, m in got.keyed))
        if self.kept is not None:
            self.around[op] = got
        return got

    def whole(self, op):
        """own() of `op` with its buffers whole. It is shared: read it, do not change it."""
        form = self.s.forms.get(op)
        got = None if self.kept is None else self.alike.get((form, self.s.serial)) or self.kept.get(op)
        if got is None:
            got = self.own(op, None, form)
            if self.kept is not None:
                self.kept[op] = got
        return got

    def own(self, op, spans, form):
        """touches() of `op`, whose number in Sched.forms is `form` (None: it has none), without its regions. spans
        None: no range is read. One that its form alone says -- it names no buffer, no semaphore, no unit of several --
        is kept for the ops of that form."""
        effects_list, is_buffer = self.effects_list, self.is_buffer
        t = Touch()
        stated = effects_list(op)
        declared = self.s.declared(op)
        if declared is None and stated == []:       # a value of its operands
            t.quiet = not len(op.regions) and all(is_buffer(r.type) for r in op.results)
            if form is not None and not len(op.regions):
                self.alike[form, self.s.serial] = t
            return t
        if declared is None:
            if stated is None:
                t.unknown = "it states no effects"
        else:
            on = [v for _, _, v in stated or () if v is not None]
            if any(is_buffer(v.type) and v not in on for v in op.operands):
                t.unknown = "a unit op that does not state what it does to a buffer it takes"
            t.keyed += [((UNIT, declared[0]), c, ALONE) for c in self.s.cells(op, *declared)]
        modes, results, lives, work = {}, list(op.results), set(), False
        span = None
        for mode, resource, value in stated or ():
            if mode == "allocate" and value is not None and value in results:
                lives.add("first")                  # its users read the value: nothing else can name the buffer yet
                continue
            if resource in (SEMAPHORE, RECORD):
                modes.setdefault(resource, set()).add(mode)
            elif resource == IN_FLIGHT or (resource == UNIT_STATE and declared):
                pass                                # the semaphore's transfers; the declaration's cells
            elif resource != MEMORY:
                t.unknown = t.unknown or "an effect on %s, which the scheduler does not know" % resource
            else:
                writes = mode != "read"
                work = work or mode in ("write", "allocate")
                if mode == "free":
                    lives.add("last")
                if value is None:
                    # inline asm that touches memory may drive a unit; an op of a declared unit does not
                    if declared is None:
                        t.unknown = t.unknown or "an effect on memory it does not name"
                    t.mem.append(Access(ANY, None, writes))
                elif not is_buffer(value.type):
                    t.mem.append(Access(ANY, None, writes))
                else:
                    if span is None:
                        span = {} if spans is None else self.spans(op, spans)
                    whole = mode in ("free", "allocate")
                    t.mem.append(Access(self.root(value), None if whole else span.get(value), writes,
                                        None if spans is None else self.lanes(op, value, writes)))
        if SEMAPHORE in modes:
            self._semaphore(op, t, modes[SEMAPHORE] == {"write"}, stated)
        if RECORD in modes:
            key = next((self.s.ir.IntegerAttr(op.attributes[k]).value for k in RECORD_KEYS if k in op.attributes),
                       None)
            t.keyed.append((RECORD, key, READ if modes[RECORD] == {"read"} else ALONE))
        if t.unknown is None and lives and not work and not t.keyed and len(lives) == 1:
            t.life = lives.pop() if len(t.mem) == sum(m == "free" for m, _, _ in stated) else None
        t.quiet = (t.unknown is None and declared is None and not len(op.regions) and not work
                   and all(is_buffer(r.type) for r in op.results))
        if (form is not None and t.unknown is None and not t.mem and SEMAPHORE not in modes and not len(op.regions)
                and (declared is None or self.s.is_one_unit(declared[0]))
                and not any(is_buffer(v.type) for v in op.operands)):
            self.alike[form, self.s.serial] = t
        return t

    def root(self, value):
        """The buffer `value` names (ir_view._root)."""
        if self.kept is None:
            return self.s.sms._root(value)
        got = self.roots.get(value)
        if got is None:
            got = self.roots[value] = self.s.sms._root(value)
        return got

    def note_parted(self, module):
        """Reads from here on the lanes of the tiles that transfers of `module` move by lanes: of those of one lane
        round, an element of axis 0 is one lane's."""
        tiles = [o.opview.sram for o in ops_named(module, *TRANSFER_OPS) if lanes.moved(o) is not None]
        width = {self.root(v): self.s.ir.MemRefType(v.type).shape[0] for v in tiles}
        self.parted = {root: n for root, n in width.items() if n <= self.s.subtarget.vector_lanes}
        self.by_lane = {}

    def state_used_lanes(self, ops):
        """On each of `ops` that loads some lanes alone of such a tile, which ones: what the waits' places are judged by
        (pipeline/tog/verify_reads.py)."""
        from .....support.bank_layout import USED_LANES
        for op in ops if self.parted else ():
            run = self.s.accessed_run(op)
            bits = self.lanes(op, op.operands[run[0]], False) if run is not None and len(op.results) else None
            if bits is not None:
                first = (bits & -bits).bit_length() - 1 if bits else 0
                op.attributes[USED_LANES] = self.s.ir.DenseI64ArrayAttr.get([first, bits.bit_length()])

    def lanes(self, op, value, writes):
        """The lanes of the tile `value` that `op` touches (lanes.py)."""
        if op.name in TRANSFER_OPS:
            return lanes.moved(op) if value == op.opview.sram else None
        if writes or not self.parted or self.root(value) not in self.parted or self.s.accessed_run(op) is None:
            return None
        held = lanes.used(op.results[0], self.s.subtarget.vector_lanes, self.by_lane)
        return None if held is None else held & (1 << self.parted[self.root(value)]) - 1

    def _semaphore(self, op, t, signals, stated):
        """The semaphore part of `op`'s Touch: a signal keeps its accesses in flight; a wait on a semaphore that is no
        constant may be of any transfer, so it touches the buffers it names, whole."""
        from .....dialect.pytorchsim import operand_number
        try:
            key = self.s.u.const_int(op.operands[operand_number(op, "semaphore")])
        except (KeyError, ValueError, IndexError):
            key = None
        t.keyed.append((SEMAPHORE, key, SIGNAL if signals and key is not None else ALONE))
        if signals:
            t.signals.append((key, list(t.mem)))
            return
        t.waits.append(key)
        if key is None:
            named = {self.s.sms._root(v) for _, resource, v in stated if resource == IN_FLIGHT and v is not None}
            t.mem += [Access(r, None, True) for r in named]

    # ---- range readers: the bytes of an access, by the form of the ops that have one ------------------------------
    def spans(self, op, spans):
        """{buffer operand: span} of the accesses of `op` a reader knows the form of; an operand left out is touched
        whole. A reader states every byte the op may touch, never fewer."""
        if op.name == TRANSFER:
            v, span = self._dram_run(op, spans)
            return {} if span is None else {v: span}
        run = self.s.accessed_run(op)
        span = None if run is None else spans.of(op, *run)
        return {} if span is None else {op.operands[run[0]]: span}

    def _dram_run(self, op, spans):
        """The DRAM side of a transfer: from its offset, every element its moved shape reaches by its strides, a
        negative stride below the offset. A mask of it (`bounds`) moves fewer; a gather, a stride known only at run
        time or a delinearized axis is not read."""
        from .....dialect.pytorchsim import moved_shape
        s, tx = self.s, op.opview
        v = tx.dram
        layout, width = s.u.strides_and_offset(v), getattr(s.ir.MemRefType(v.type).element_type, "width", None)
        if (layout is None or layout[1] != 0 or not width or width % 8 or tx.gather_indices is not None
                or "delinearize" in op.attributes or len(list(tx.dyn_strides)) or tx.dyn_offset_stride is not None):
            return v, None
        width //= 8
        if s.u.elem_bytes(s.ir.ShapedType(tx.sram.type).element_type) != width:
            return v, None
        shape = list(moved_shape(op))
        strides = [s.ir.IntegerAttr(x).value for x in s.ir.ArrayAttr(op.attributes["dram_strides"])]
        if len(shape) != len(strides) or any(n <= 0 for n in shape):
            return v, None
        reach = [(n - 1) * k for n, k in zip(shape, strides)]
        low, high = sum(min(0, r) for r in reach), sum(max(0, r) for r in reach)
        return v, spans.at(v, tx.dram_offset, low, high - low + 1, width)

    # ---- conflicts -----------------------------------------------------------------------------
    def may_alias(self, a, b):
        return a is ANY or b is ANY or self.s.may_alias(a, b)

    def conflict(self, a, b, ranges=True):
        """Whether two Touches keep their order: the rule itself, asked of one pair. A unit's cells are left to the
        caller (its state machine). ranges False: buffers are compared whole."""
        if a.unknown is not None or b.unknown is not None:
            return not a.nothing and not b.nothing
        for x in a.mem:
            for y in b.mem:
                if ((x.writes or y.writes) and self.may_alias(x.root, y.root)
                        and not (ranges and x.root == y.root and (apart(x.span, y.span) or lanes_apart(x, y)))):
                    return True
        return any(f == g and f[0] != UNIT and (None in (j, k) or j == k) and (ALONE in (m, n) or m != n)
                   for f, j, m in a.keyed for g, k, n in b.keyed)

    def signalled(self, func):
        """{semaphore (None: not a constant): the accesses, whole, of every transfer on it in `func`}."""
        out = {}
        senders = self.senders.get(func)
        if senders is None:
            senders = [x for x in self.s.u.walk(func) if self.s.signals(x)]
            if self.kept is not None:
                self.senders[func] = senders
        for _, x in sorted(zip(self.s.u.places_in_walk(senders), senders), key=lambda at: at[0]):
            for key, mem in self.whole(x).signals:
                out.setdefault(key, []).extend(mem)
        return {k: list(dict.fromkeys(mem)) for k, mem in out.items()}


class Graph:
    """The order of one block: per op its Touch (`touch`), its accesses with those it takes from transfers (`mem`),
    the ops it depends on (`preds`, all earlier), of them those whose result it reads (`reads`) and the transfers
    whose completion it waits for (`completes`); `taken`: {transfer: the wait or region that takes it}. `preds` and
    `reads` ascend."""

    def __init__(self, n, reads):
        self.touch, self.mem, self.preds, self.reads = [], [[] for _ in range(n)], None, reads
        self.completes, self.taken = [set() for _ in range(n)], {}

    def kind(self, i):
        """'unknown' (its effects), 'unit' (it reads or changes a unit's state), 'access', or 'value' (it touches
        nothing: its operands alone order it)."""
        t = self.touch[i]
        return ("unknown" if t.unknown is not None else "value" if t.nothing
                else "unit" if any(f[0] == UNIT and k is not None for f, k, _ in t.keyed) else "access")


def graph(effects, ops, entry, unit_edges=None, forms=None):
    """The Graph of a block's `ops`. entry: whether the block is its function's first (nothing is in flight before
    it; else every transfer of the function may be). unit_edges(i): the ops i stays behind by what its unit's Steps say
    beyond the cells, asked for each op in program order; None: the units' own order is left out (its caller walks
    the state machines), what a unit's op does to anything else is not. forms: the ops' numbers in Sched.forms, where
    the caller has them.
    The dependences are native (BlockGraph.h); here is what each op touches, and what a wait takes. Cost: each access
    meets only the accesses of its buffer and of those that may be the same memory, by position within one line of
    bytes; a write of a whole buffer stands for every access before it."""
    s = effects.s
    n = len(ops)
    g = Graph(n, native().reads_within(ops))
    order, spans = native().BlockGraph(g.reads), native().Spans()
    numbers, used = _numbers(), {}          # used: Touch -> its keyed resources, by numbers
    roots, loose = {ANY: 0}, [ANY]          # roots: the buffers met so far -> their numbers
    pending = {}            # semaphore -> [(transfer of the block or None, its accesses)] since its last wait
    outside = None if not entry else {}
    scalars = []
    forms = [s.forms.get(op) for op in ops] if forms is None else forms

    def in_flight(key):
        """What a wait on `key` takes. Before the block's first wait on it, the transfers of other blocks and of the
        block's last run too."""
        nonlocal outside
        if outside is None:
            outside = effects.signalled(s.function_of(ops[0]))
            pending[None] = ([(None, outside[None])] if None in outside else []) + pending.get(None, [])
        got = pending.get(key)
        if got is None:
            got = pending[key] = [(None, outside[key])] if key in outside else []
        return got

    def number(root):
        """The number of the buffer `root` in `order`, which learns of a new one which of those met so far may be its
        memory."""
        got = roots.get(root)
        if got is None:
            fresh = s.is_fresh(root)
            others = [roots[r] for r in (loose if fresh else roots) if effects.may_alias(root, r)]
            got = roots[root] = len(roots)
            order.root(got, others)
            if not fresh:
                loose.append(root)
        return got

    for i, op in enumerate(ops):
        t = effects.touches(op, spans, forms[i])
        g.touch.append(t)
        if len(op.regions):
            order.behind(i, scalars)    # a later pass may read a scalar of the block where the region op stands
        elif t.nothing and s.scalar(op):
            scalars.append(i)
        if t.nothing and not t.waits and not t.signals:
            continue
        mem = g.mem[i] = list(t.mem)
        began = bool(t.waits) and not len(op.regions)   # a wait whose transfers all began before the block
        for key in t.waits:
            if key is None:         # of any transfer: it touches what it names, and takes none from a later wait
                began &= all(j is None for got in pending.values() for j, _ in got)
                continue
            for j, accesses in in_flight(key) + pending.get(None, []):
                began &= j is None
                mem += accesses
                if j is not None:
                    g.completes[i].add(j)
                    g.taken[j] = i
            if not len(op.regions):
                pending[key] = []       # a region may run no trip, or signal again after its wait
        if g.completes[i]:
            order.behind(i, list(g.completes[i]))
        for key, accesses in t.signals:
            if key is not None:
                in_flight(key)
            pending.setdefault(key, []).append((None if len(op.regions) else i, accesses))
        if t.nothing:
            continue
        if t.unknown is not None:
            order.unknown(i)
            continue
        uses = used.get(t)
        if uses is None:
            uses = used[t] = [(numbers[family], -1 if key is None else numbers[family, key], mode)
                              for family, key, mode in t.keyed if family[0] != UNIT or unit_edges is not None]
        behind = () if unit_edges is None else unit_edges(i)
        if behind:
            order.behind(i, behind)
        order.touch(i, uses, [(number(a.root), a.span, a.writes, _words(a.lanes))
                              for a in (dict.fromkeys(mem) if t.waits else mem)], began)
    g.preds = order.take()
    open_ = {j for j, t in enumerate(g.touch) if t.signals and j not in g.taken and not len(ops[j].regions)}
    if open_:
        for completes, preds in zip(g.completes, g.preds):
            completes.update(open_.intersection(preds))
    return g


def _words(bits):
    """The bits of an int in 64-bit words, the lowest first (BlockGraph::Lanes); None: None."""
    return None if bits is None else [bits >> k & (1 << 64) - 1 for k in range(0, max(bits.bit_length(), 1), 64)]


def _numbers():
    """A dict that numbers its keys in the order they are asked for."""
    numbers = defaultdict(lambda: len(numbers))
    return numbers


def in_flight_conflicts(effects, g, order):
    """[(transfer, op)]: each op `order` puts between a transfer and the wait that takes it that conflicts with the
    transfer -- it reads what may not have landed, or writes what may still be read. Two transfers on one semaphore are
    one another's parts. Linear in the accesses: an op is compared with the transfers in flight on its buffers."""
    flying, loose, out = {}, {}, []         # root -> {transfer: its accesses there}; the roots that are not fresh
    pos = {x: k for k, x in enumerate(order)}
    lands = {}
    for j, i in g.taken.items():
        lands.setdefault(i, []).append(j)
    semaphore = {j: g.touch[j].signals[0][0] for j in g.taken}
    for x in order:
        for j in lands.get(x, ()):
            for a in g.mem[j]:
                (flying.get(a.root) or {}).pop(j, None)
        met = set()
        for a in g.touch[x].mem:
            roots = [a.root] + [r for r in (flying if a.root is ANY or not effects.s.is_fresh(a.root) else loose)
                                if r != a.root and effects.may_alias(a.root, r)]
            for r in roots:
                for j, accesses in (flying.get(r) or {}).items():
                    if j not in met and semaphore.get(x, ()) != semaphore[j] and any(
                            (a.writes or b.writes)
                            and not (r == a.root and (apart(a.span, b.span) or lanes_apart(a, b))) for b in accesses):
                        met.add(j)
        out += [(j, x) for j in sorted(met)]
        if x in semaphore and pos[g.taken[x]] > pos[x]:
            for a in g.mem[x]:
                flying.setdefault(a.root, {}).setdefault(x, []).append(a)
                if a.root is ANY or not effects.s.is_fresh(a.root):
                    loose[a.root] = True
    return out
