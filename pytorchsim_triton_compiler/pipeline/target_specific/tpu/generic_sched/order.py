"""order: which ops of a block keep their program order, and why. Two ops keep it only when one reads the other's
result, or both touch one resource in modes that do not commute; an op whose effects cannot be known keeps it against
every op that touches anything.

What an op touches (Effects.touches) is what it states through MLIR's memory-effects interface (the dialect's
effects_list) and, for a unit's op, the cells its unit's declaration names -- never what the op is called:

  memory              a buffer (by its root) and, where a range reader can tell, the bytes of it; reads commute
  a unit's cell       (unit, cell): the unit's own address space, one use at a time (scheduler.UNIT_OPTIONAL "cells");
                      which push a pop takes from is the Steps' (graph's `producer_of`)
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

Only the edge from a transfer the work-item waits for (Effects.is_waited_for: a load) to the wait that takes it is a
COMPLETION (it carries the transfer's time); every other edge is order. Such a transfer no wait of the block takes
completes at each op that depends on it."""

import bisect
from collections import namedtuple

from .....dialect.pytorchsim import native

MEMORY, SEMAPHORE, IN_FLIGHT = "", "pytorchsim::Semaphore", "pytorchsim::InFlight"
RECORD, UNIT_STATE = "pytorchsim::RuntimeAttribute", "pytorchsim::UnitState"
UNIT = "unit"                                       # the family (UNIT, unit) of a unit's cells
READ, SIGNAL, ALONE = "read", "signal", "alone"     # READ-READ and SIGNAL-SIGNAL commute
ANY = "any buffer"                                  # the root of an access whose buffer no operand names
STATE_CELL = "state"                                # the one cell of a unit that declares none
RECORD_KEYS = ("runtime_attribute", "id")           # a gather's name of its record; a record's own

Access = namedtuple("Access", "root span writes")   # span: ((base, terms), first byte, bytes), None: the whole buffer


class Touch:
    """What one op touches. unknown: why its effects cannot be known, else None; mem: its Accesses; keyed:
    [(family, key, mode)], key None: every key of the family; signals: [(semaphore or None, the Accesses in flight
    until its wait)]; waits: the semaphores it waits on; life: "first" / "last" for an op that only begins / ends
    buffers' lives; quiet: nothing it does is an instruction's work (Effects.touches)."""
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
            return [a if a.span is None else a._replace(span=None) for a in mem]
        t = Touch()
        t.unknown, t.life, t.quiet, t.keyed, t.waits = self.unknown, self.life, self.quiet, self.keyed, self.waits
        t.mem, t.signals = all_of(self.mem), [(k, all_of(mem)) for k, mem in self.signals]
        return t


def apart(a, b):
    """Whether two spans of one buffer share no byte: both known, counted from one value with one variable part."""
    return a is not None and b is not None and a[0] == b[0] and (a[1] + a[2] <= b[1] or b[1] + b[2] <= a[1])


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
    """The effect query. `sched`: the scheduler.Sched whose declarations and alias facts it reads."""

    def __init__(self, sched):
        from .....dialect.pytorchsim import effects_list
        from .....support.tts_access import is_buffer
        self.s, self.effects_list, self.is_buffer = sched, effects_list, is_buffer
        self.kept = None        # op -> whole(op); None: not kept, as ops are made and erased and a new one may be
                                # taken for one gone
        self.still = {}         # Sched.forms' number -> the Touch of an op of that form, when it states it touches nothing
        self.roots = {}         # buffer value -> its root, while `kept`

    # ---- what an op touches --------------------------------------------------------------------
    def touches(self, op, memo=None):
        """The Touch of `op`; a region op's is its own effects and those of every op under it, the buffers whole,
        those allocated under it left out. `memo`: the linear forms read so far (ir_view._linear)."""
        still = self.still.get(self.s.forms.get(op))
        if still is not None:
            return still
        own = self.own(op, {} if memo is None else memo)
        if self.kept is not None and op not in self.kept:
            self.kept[op] = own.whole()
        if not len(op.regions):
            return own
        inner = [(x, self.whole(x)) for x in self.s.u.walk(op)]
        got = merged([own] + [t for _, t in inner])
        made = {r for x, t in inner if t.life == "first" for r in x.results}
        got.mem = [a for a in got.mem if a.root not in made]
        got.keyed = list(dict.fromkeys((f, None if f[0] == UNIT else k, m) for f, k, m in got.keyed))
        return got

    def whole(self, op):
        """own() of `op` with its buffers whole. It is shared: read it, do not change it."""
        got = None if self.kept is None else self.still.get(self.s.forms.get(op)) or self.kept.get(op)
        if got is None:
            got = self.own(op, None)
            if self.kept is not None:
                self.kept[op] = got
        return got

    def own(self, op, memo):
        """touches() of `op` without its regions. memo None: no range is read."""
        effects_list, is_buffer = self.effects_list, self.is_buffer
        t = Touch()
        stated = effects_list(op)
        declared = self.s.declared(op)
        if declared is None and stated == []:       # a value of its operands
            t.quiet = not len(op.regions) and all(is_buffer(r.type) for r in op.results)
            form = self.s.forms.get(op)
            if form is not None and not len(op.regions):
                self.still[form] = t
            return t
        if declared is None:
            if stated is None:
                t.unknown = "it states no effects"
        else:
            on = [v for _, _, v in stated or () if v is not None]
            if any(is_buffer(v.type) and v not in on for v in op.operands):
                t.unknown = "a unit op that does not state what it does to a buffer it takes"
            t.keyed += [((UNIT, declared[0]), c, ALONE) for c in self.s.cells(*declared)]
        modes, results, lives, work = {}, list(op.results), set(), False
        spans = None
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
                    if spans is None:
                        spans = {} if memo is None else self.spans(op, memo)
                    whole = mode in ("free", "allocate")
                    t.mem.append(Access(self.root(value), None if whole else spans.get(value), writes))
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
        return t

    def root(self, value):
        """The buffer `value` names (ir_view._root)."""
        if self.kept is None:
            return self.s.sms._root(value)
        got = self.roots.get(value)
        if got is None:
            got = self.roots[value] = self.s.sms._root(value)
        return got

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
        elif key is not None:
            t.waits.append(key)
        else:
            named = {self.s.sms._root(v) for _, resource, v in stated if resource == IN_FLIGHT and v is not None}
            t.mem += [Access(r, None, True) for r in named]

    # ---- range readers: the bytes of an access, by the form of the ops that have one ------------------------------
    def spans(self, op, memo):
        """{buffer operand: span} of the accesses of `op` a reader knows the form of; an operand left out is touched
        whole. A reader states every byte the op may touch, never fewer."""
        read = _READERS.get(op.name)
        if read is None:
            return {}
        try:
            v, span = read(self, op, memo)
        except (KeyError, IndexError, ValueError, TypeError):
            return {}                               # not the form the reader knows
        return {} if span is None else {v: span}

    def _run(self, acc, memo):
        """The span of ir_view._access's (buffer, indices, length, writes); an index may be an int."""
        got = self.s.sms._span(acc, memo)
        return acc[0], None if got is None else ((got[0], got[1]), got[2], got[3])

    def _transfer_run(self, op, memo):
        form = self.s.forms.get(op)
        if form is None:
            return self._run(self.s.sms._access(op), memo)
        key = (self.s.sms._access_form, form)
        if key not in memo:
            memo[key] = self.s.sms._access_form(op)
        return self._run(self.s.sms._access_as(op, memo[key]), memo)

    def _affine_run(self, op, memo):
        got = self.s.affine_access(op)
        return (None, None) if got is None else self._run(got, memo)

    def _element_run(self, op, memo):
        at = 1 if op.name.endswith("store") else 0
        value = op.operands[0] if at else op.results[0]
        n = 1
        if isinstance(value.type, self.s.ir.VectorType):
            shape = self.s.ir.VectorType(value.type).shape
            if len(shape) != 1 or self.s.ir.VectorType(value.type).scalable:
                return None, None               # a scalable vector's length is its registers'
            n = shape[0]
        return self._run((op.operands[at], list(op.operands)[at + 1:], n, bool(at)), memo)

    def _dram_run(self, op, memo):
        """The DRAM side of a transfer: from its offset, every element its moved shape reaches by its strides, a
        negative stride below the offset. A mask of it (`bounds`) moves fewer; a gather, a stride known only at run
        time or a delinearized axis is not read."""
        from .....dialect.pytorchsim import moved_shape
        s, tx = self.s, op.opview
        v = tx.dram
        got = s.sms._layout_bytes(v.type)
        if (got is None or got[1] != 0 or tx.gather_indices is not None or "delinearize" in op.attributes
                or len(list(tx.dyn_strides)) or tx.dyn_offset_stride is not None):
            return v, None
        width = got[2]
        if s.u.elem_bytes(s.ir.ShapedType(tx.sram.type).element_type) != width:
            return v, None
        shape = list(moved_shape(op))
        strides = [s.ir.IntegerAttr(x).value for x in s.ir.ArrayAttr(op.attributes["dram_strides"])]
        if len(shape) != len(strides) or any(n <= 0 for n in shape):
            return v, None
        terms, start = s.sms._linear(tx.dram_offset, memo)
        reach = [(n - 1) * k for n, k in zip(shape, strides)]
        low, high = sum(min(0, r) for r in reach), sum(max(0, r) for r in reach)
        base, _ = s.sms._byte_base(v)
        return v, ((base, frozenset((k, c * width) for k, c in terms.items() if c)), (start + low) * width,
                   (high - low + 1) * width)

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
                        and not (ranges and x.root == y.root and apart(x.span, y.span))):
                    return True
        return any(f == g and f[0] != UNIT and (None in (j, k) or j == k) and (ALONE in (m, n) or m != n)
                   for f, j, m in a.keyed for g, k, n in b.keyed)

    def signalled(self, func):
        """{semaphore (None: not a constant): the accesses, whole, of every transfer on it in `func`}."""
        out = {}
        for x in self.s.u.walk(func):
            for key, mem in self.whole(x).signals:
                out.setdefault(key, []).extend(mem)
        return {k: list(dict.fromkeys(mem)) for k, mem in out.items()}

    def is_waited_for(self, op):
        """Whether the work-item ever waits for the transfer `op`: for a load the TOG holds. A store's wait orders what
        follows it and is no barrier of the TOG (tog/place_barriers.py)."""
        from .....dialect.pytorchsim import TRANSFER_OPS
        return op.name in TRANSFER_OPS and self.s.ctx.is_load(op)

    def waited_for(self, func):
        """The semaphores (None: not a constant) that a transfer of `func` the work-item waits for signals."""
        return {key for x in self.s.u.walk(func) for key, _ in self.whole(x).signals if self.is_waited_for(x)}

    def settled(self, ops):
        """The Touch of each op, read outside any block's order: a wait takes the accesses of every transfer of its
        function on its semaphore."""
        out, every = [self.touches(op) for op in ops], None
        for op, t in zip(ops, out):
            if t.waits:
                every = self.signalled(self.s.function_of(op)) if every is None else every
                for k in t.waits + [None]:
                    t.mem += every.get(k, [])
        return out


_READERS = {"vector.transfer_read": Effects._transfer_run, "vector.transfer_write": Effects._transfer_run,
            "affine.vector_load": Effects._affine_run, "affine.vector_store": Effects._affine_run,
            "affine.load": Effects._affine_run, "affine.store": Effects._affine_run,
            "memref.load": Effects._element_run, "memref.store": Effects._element_run,
            "vector.load": Effects._element_run, "vector.store": Effects._element_run,
            "pytorchsim.transfer": Effects._dram_run}


class _Resource:
    """One keyed resource's last uses: the group of its mode and the group before it."""
    __slots__ = ("mode", "group", "before")

    def __init__(self, group):
        self.mode, self.group, self.before = None, group, ()


class _Buffer:
    """The accesses of one buffer since the last write of all of it: every one by kind (reads, writes), those of no
    known range, and per (base, terms) the runs on that one line, sorted by first byte, with the longest length."""
    __slots__ = ("all", "whole", "lines")

    def __init__(self):
        self.all, self.whole, self.lines = ([], []), ([], []), {}

    def meet(self, span, writes, out):
        """Add to `out` the ops whose access an access (span, writes) of this buffer keeps order with."""
        for kind in ((0, 1) if writes else (1,)):
            if span is None:
                out.update(self.all[kind])
                continue
            out.update(self.whole[kind])
            for line, per in self.lines.items():
                runs, members, longest = per[kind]
                if line != span[0]:
                    out.update(members)
                    continue
                start, end = span[1], span[1] + span[2]
                lo = bisect.bisect_right(runs, (start - longest[0], float("inf"), 0))
                for c, j, n in runs[lo:bisect.bisect_left(runs, (end, -1, 0))]:
                    if c + n > start:
                        out.add(j)

    def add(self, i, span, writes):
        self.all[writes].append(i)
        if span is None:
            self.whole[writes].append(i)
            return
        per = self.lines.setdefault(span[0], (([], [], [0]), ([], [], [0])))
        runs, members, longest = per[writes]
        bisect.insort(runs, (span[1], i, span[2]))
        members.append(i)
        longest[0] = max(longest[0], span[2])


class Graph:
    """The order of one block: per op its Touch (`touch`), its accesses with those it takes from transfers (`mem`),
    the ops it depends on (`preds`, all earlier), of them those whose result it reads (`reads`) and the transfers
    whose completion it waits for (`completes`); `taken`: {transfer: the wait or region that takes it}; `barriers`: the
    waits that a transfer the work-item waits for signals."""

    def __init__(self, n):
        self.touch, self.mem, self.preds, self.reads = [], [[] for _ in range(n)], [], []
        self.completes, self.taken, self.barriers = [set() for _ in range(n)], {}, set()

    def kind(self, i):
        """'unknown' (its effects), 'unit' (it reads or changes a unit's state), 'access', or 'value' (it touches
        nothing: its operands alone order it)."""
        t = self.touch[i]
        return ("unknown" if t.unknown is not None else "value" if t.nothing
                else "unit" if any(f[0] == UNIT and k is not None for f, k, _ in t.keyed) else "access")


def graph(effects, ops, entry, unit_edges=None):
    """The Graph of a block's `ops`. entry: whether the block is its function's first (nothing is in flight before
    it; else every transfer of the function may be). unit_edges(i): the ops i stays behind by what its unit's Steps say
    beyond the cells, asked for each op in program order; None: the units' own order is left out (its caller walks
    the state machines), what a unit's op does to anything else is not.
    Cost: each access meets only the accesses of its buffer and of those that may be the same memory, by position
    within one line of bytes; a write of a whole buffer stands for every access before it."""
    s = effects.s
    n = len(ops)
    g = Graph(n)
    uses = native().reads_within(ops)
    memo = {}
    keyed, buffers, partners, loose = {}, {}, {ANY: [ANY]}, [ANY]
    pending = {}            # semaphore -> [(transfer of the block or None, its accesses)] since its last wait
    outside = None if not entry else {}
    waited_for = None       # the semaphores of the transfers the work-item waits for
    last_unknown, since, scalars = None, [], []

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

    def meet(root):
        """The buffers met so far that may be `root`'s memory, itself among them."""
        if root not in partners:
            fresh = s.is_fresh(root)
            mine = [r for r in (loose if fresh else list(partners)) if effects.may_alias(root, r)]
            for r in mine:
                partners[r].append(root)
            partners[root] = [root] + mine
            if not fresh:
                loose.append(root)
        return partners[root]

    for i, op in enumerate(ops):
        t = effects.touches(op, memo)
        g.touch.append(t)
        reads = set(uses[i])
        g.reads.append(reads)
        preds = set(reads)
        g.preds.append(preds)
        if len(op.regions):
            preds.update(scalars)       # a later pass may read a scalar of the block where the region op stands
        elif t.nothing and s.scalar(op):
            scalars.append(i)
        mem = g.mem[i] = list(t.mem)
        began = bool(t.waits) and not len(op.regions)   # a wait whose transfers all began before the block
        for key in t.waits:
            for j, accesses in in_flight(key) + pending.get(None, []):
                began &= j is None
                mem += accesses
                if j is not None:
                    preds.add(j)
                    g.taken[j] = i
                    if effects.is_waited_for(ops[j]):
                        g.completes[i].add(j)
            if not len(op.regions):
                pending[key] = []       # a region may run no trip, or signal again after its wait
        if t.waits or (not t.signals and t.stated(SEMAPHORE)):
            if waited_for is None:
                waited_for = effects.waited_for(s.function_of(op))
            if waited_for and (not t.waits or not waited_for.isdisjoint([None, *t.waits])):
                g.barriers.add(i)
        for key, accesses in t.signals:
            if key is not None:
                in_flight(key)
            pending.setdefault(key, []).append((None if len(op.regions) else i, accesses))
        if t.nothing:
            continue
        if last_unknown is not None:
            preds.add(last_unknown)
        if t.unknown is not None:
            preds.update(since)
            last_unknown, since, keyed, buffers = i, [], {}, {}
            continue
        for family, key, mode in t.keyed:
            if family[0] == UNIT and unit_edges is None:
                continue
            every, of = keyed.setdefault(family, ([], {}))
            if key is None:
                preds.update(every)
                for r in of.values():
                    preds.update(r.group)
                keyed[family] = ([i], {})
                continue
            r = of.get(key)
            if r is None:
                r = of[key] = _Resource(list(every))
            if r.mode != mode or mode == ALONE:
                r.mode, r.before, r.group = mode, r.group, []
            preds.update(r.before)
            r.group.append(i)
        if unit_edges is not None:
            preds.update(unit_edges(i))
        mem = list(dict.fromkeys(mem))
        for a in mem:
            for root in meet(a.root):
                b = buffers.get(root)
                if b is not None:
                    b.meet(a.span if root == a.root else None, a.writes, set() if began else preds)
        for a in mem:
            if a.writes and a.span is None and not began:
                if a.root is ANY:
                    buffers.clear()
                buffers[a.root] = _Buffer()
            buffers.setdefault(a.root, _Buffer()).add(i, a.span, a.writes)
        preds.discard(i)
        since.append(i)
    for i in range(n):
        g.completes[i].update(j for j in g.preds[i]
                              if j not in g.taken and g.touch[j].signals and effects.is_waited_for(ops[j]))
    return g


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
                            (a.writes or b.writes) and not (r == a.root and apart(a.span, b.span)) for b in accesses):
                        met.add(j)
        out += [(j, x) for j in sorted(met)]
        if x in semaphore and pos[g.taken[x]] > pos[x]:
            for a in g.mem[x]:
                flying.setdefault(a.root, {}).setdefault(x, []).append(a)
                if a.root is ANY or not effects.s.is_fresh(a.root):
                    loose[a.root] = True
    return out
