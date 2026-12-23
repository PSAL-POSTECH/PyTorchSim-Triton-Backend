"""registers: a block's order within the core's vector register file (critical.py's last stage; its MODEL and graph).

The placement on the calendar counts issue slots, latencies and the units' rates, not registers: the order it gives may
hold many times the registers there are, and what the register allocator then stores and reads back is work no stage
placed. Here the registers are a resource of the order, in two steps over the whole block:

  few_registers   the calendar's order kept for the ops that make no register value (pushes, stores, transfers: what
                  the block is for), every other op right before the first of them that needs it, and an op, or a run of
                  ops each the only reader of the one before, that ends with no more registers held than it began with as
                  soon as its operands are there. A value then lives from its reader's need, not from its own;
  within          that order issued on the calendar cycle by cycle, as the core issues: in order. A cycle nothing can be
                  issued in is given to a later op whose operands are there, when the registers of every op it passes
                  leave room for what it makes (less what it is the last to read). So a value is made early exactly as
                  far as registers are free for it, and no op passed holds more than the file unless it did already.

critical.order_block keeps the calendar's order when that, with the cycles its spills take, is the shorter.
Both read only the graph's edges (critical.build_graph: the dependences of order.py, the units' order and their room),
so a pop delayed for its registers is never behind a push that needs its room."""
import bisect


def groups_held(m, G):
    """Per op the registers its result holds while something is still to read it (0: nothing does)."""
    U, esc = G["U"], G["esc"]
    return [m["regs"][x] if (U[x] or esc[x]) else 0 for x in range(m["n"])]


def spill_cycles(m, order, calendar):
    """The cycles `order` pays for the values the file does not hold: each stored once and read back at its next reader
    (critical.registers_held), on the core's memory ports, a reader waiting for its value."""
    from .critical import registers_held
    spilled = []
    registers_held(m, order, spilled)
    wait = max([m["lat"][x] for x in order if m["load"][x]] + [0])
    return sum(calendar.span(what, m["regs"][v]) + (wait if what == "load" else 0) for what, v in spilled)


def few_registers(m, G, order):
    """The nodes of `order` (module text, first step). Boundaries keep their place."""
    n, E, S, R, U, esc, node = m["n"], G["E"], G["S"], G["R"], G["U"], G["esc"], G["node"]
    held = groups_held(m, G)
    seq = [x for x in order if node[x]]
    pos = {x: k for k, x in enumerate(seq)}
    left = [len(U[x]) for x in range(n)]            # readers still to come
    done = [not node[x] for x in range(n)]
    out = []
    # a value of no register made of such values alone (an address): it can be made wherever it is needed
    free = [False] * n
    for x in range(n):
        if node[x]:
            free[x] = m["kind"][x] == "value" and not m["regs"][x] and all(free[p] for p in E[x])

    def ready(x, run=()):
        return not m["boundary"][x] and all(done[p] or free[p] or p in run for p in E[x])

    def settling_run(x):
        """x, its only reader, that one's only reader .. up to the first after which no more registers are held than
        before x; None when an op that is not ready, or has several readers, comes first."""
        run, more = [], 0
        while True:
            more += held[x] - sum(held[p] for p in R[x] if (left[p] == 1 and not esc[p]) or p in run)
            run.append(x)
            if more <= 0:
                return run
            if len(U[x]) != 1 or esc[x] or done[U[x][0]] or not ready(U[x][0], run):
                return None
            x = U[x][0]

    def emit(x):
        done[x] = True
        out.append(x)
        for p in R[x]:
            left[p] -= 1

    def emit_with_free(goal):
        """`goal` behind what it depends on that is not emitted yet, depth first; yields each op emitted."""
        stack, seen = [(goal, iter(sorted(E[goal], key=pos.get)))], {goal}
        while stack:
            x, preds = stack[-1]
            p = next((p for p in preds if not done[p] and p not in seen), None)
            if p is not None:
                seen.add(p)
                stack.append((p, iter(sorted(E[p], key=pos.get))))
                continue
            stack.pop()
            if not done[x]:
                emit(x)
                yield x

    def settle(x):
        todo = [x]
        for y in todo:
            near = set(S[y])
            for p in R[y]:
                if left[p]:
                    near.update(U[p])
            for s in sorted(near, key=pos.get):
                if done[s] or not ready(s) or not any(held[p] for p in R[s]):
                    continue
                run = settling_run(s)
                if run:
                    for z in run:
                        for _ in emit_with_free(z):
                            pass
                    todo += run

    def pull(goal):
        """`goal` behind everything it depends on, whatever that lets settle right behind it."""
        for x in emit_with_free(goal):
            if held[x] or R[x]:
                settle(x)

    def segment(xs):
        for x in xs:
            if not done[x] and not held[x] and m["kind"][x] != "value":
                pull(x)
        for x in xs:
            if not done[x]:
                pull(x)
    here = []
    for x in seq:
        if m["boundary"][x]:
            segment(here)
            emit(x)
            here = []
        else:
            here.append(x)
    segment(here)
    return out


def reach(m, span):
    """How many ops of the order past the first one not issued may go before it: as many as the core issues in the
    longest time an op of its own keeps a reader waiting. Past that no such wait has a cycle left to give."""
    own = [span[x] - 1 + m["lat"][x] for x in span if m["cls"][x] in ("op", "valu", "load")]
    return int(m["width"]) * max(own + [1])


class File:
    """The vector registers as the register allocator behind the scheduler hands them out: aligned groups, the widest
    values first, each to the first group free of values as wide (llc's greedy allocator: by class priority, then in
    the order of the text); the narrower ones get what those leave. A value here is given a group when it is issued:
    one of the widest the group it will get -- with a narrower value alive there one of the two would be stored and
    read back, so there is none for it yet --, a narrower one the free group the widest come to last.
    A mask is read from register 0 alone, where the allocator copies it when it stands elsewhere: an op under a mask
    needs that register free, so no value that stands there may live over one, and a mask is counted elsewhere."""

    def __init__(self, registers, widest):
        self.widest = widest
        # the order the widest are handed out in: the first group, which holds register 0, last
        self.first = [*range(widest, registers, widest), 0]
        self.used = {}                                  # width -> the registers values of that width hold (bits)
        self.at = {}                                    # value -> [(width, bits)]

    def seat(self, width, leaving, keep_out):
        """The groups [(width, bits)] a value of `width` registers would be given, or None. `leaving`: values whose
        groups are free for it; `keep_out`: registers (bits) it may not have."""
        left = 0
        for v in leaving:
            for _, bits in self.at.get(v, ()):
                left |= bits
        full = self.used.get(self.widest, 0) & ~left
        every = keep_out
        for bits in self.used.values():
            every |= bits & ~left
        got = []
        while width >= self.widest:
            group = (1 << self.widest) - 1
            bits = next((group << s for s in self.first if not (group << s) & (full | keep_out)), None)
            if bits is None or bits & every:
                return None
            got.append((self.widest, bits))
            full, every, width = full | bits, every | bits, width - self.widest
        if width:
            group = (1 << width) - 1
            bits = next((group << s + i for s in reversed(self.first) for i in range(0, self.widest, width)
                         if not (group << s + i) & every), None)
            if bits is None:
                return None
            got.append((width, bits))
        return got

    def take(self, v, groups):
        self.at[v] = groups
        for w, bits in groups:
            self.used[w] = self.used.get(w, 0) | bits

    def leave(self, v):
        for w, bits in self.at.pop(v, ()):
            self.used[w] &= ~bits

    def mask_free(self):
        return not any(bits & 1 for bits in self.used.values())


def within(m, G, order, calendar, configuration):
    """(the nodes of `order` placed cycle by cycle (module text, second step), {op: its cycle}). `calendar`: an empty
    critical.Calendar; `configuration`: critical.configuration. An op of another vector configuration than the last
    one's is issued first in its cycle (the vsetvli before it ends the issue group), and only in a cycle that has no
    op of the last one's to give. An op whose result finds no group (File) waits while another op may free one, but no
    longer than storing the value and reading it back takes; then it is issued without."""
    E, S, R, U, esc, PORT = G["E"], G["S"], G["R"], G["U"], G["esc"], G["PORT"]
    regs, mask, registers = m["regs"], m["mask"], m["registers"]
    prod, ahead = m["producer"], m.get("ahead") or [0] * m["n"]
    held = groups_held(m, G)
    N, at = len(order), {x: k for k, x in enumerate(order)}
    req = {x: calendar.req(m, x) for x in order}
    span = {x: req[x][3] if req[x] else 1 for x in order}
    window = reach(m, span)
    config = {x: configuration(m, x) for x in order}
    readers = {x: [at[u] for u in U[x]] for x in order if held[x]}
    last = {x: N if esc[x] else max(readers[x]) for x in readers}       # position of a value's last reader
    masked = sorted({k for x in readers if mask[x] for k in readers[x]})        # positions of the ops under a mask
    most = [registers] * N                  # the registers there are at a position: under a mask, less register 0's group
    for k in masked:
        most[k] -= max(1, regs[order[k]])
    count = [0] * (N + 2)                   # registers held while the op at a position is issued, its result included
    for x in readers:
        count[at[x]] += held[x]
        count[min(last[x], N - 1) + 1] -= held[x]
    for k in range(1, N):
        count[k] += count[k - 1]
    # A vector constant some op needs in registers stands in them from its first such reader to its last.
    stands, standing = m["stands"], {}      # constant -> the positions of those readers still to come
    for x in order:
        for p in m["reads"][x]:
            if m["regs_as_operand"][p] and x in stands[p]:
                standing.setdefault(p, []).append(at[x])
    for p, ks in standing.items():
        for k in range(min(ks), max(ks) + 1):
            count[k] += m["regs_as_operand"][p]
    issued = [False] * N
    cycle, taken = {}, {}                   # op -> the cycle it is issued in; the later one its unit takes it in
    wants, when, open_ = {x: len(E[x]) for x in order}, {}, []
    fences = [k for k, x in enumerate(order) if m["boundary"][x]] + [N]
    groups = File(registers, m["widest_group"])
    load = max([m["lat"][x] for x in order if m["load"][x]] + [0])

    def spill_cycles(x):
        """The cycles storing x's result and reading it back takes."""
        return calendar.span("store", held[x]) + calendar.span("load", held[x]) + load

    def opened(x):
        """x's predecessors are issued: when its operands are there, and when its port is."""
        t = port = 0
        q = int(ahead[x])
        for p, l_ in E[x].items():
            c = taken[p] if p in taken and (p in PORT[x] or prod[x] == p) else cycle[p]
            if q and p in PORT[x]:
                port = max(port, c + l_)
                l_, c = PORT[x][p], cycle[p]
            t = max(t, c + l_)
        when[x] = (t, max(t, port), q)
        bisect.insort(open_, at[x])

    def after(p, k):
        """The position of p's last reader when the op at k is issued now (-1: that one is it)."""
        return N if esc[p] else max((u for u in readers[p] if not issued[u] and u != k), default=-1)

    def merged(x):
        """Whether x becomes one instruction with its only reader, an op under a mask: it writes where a mask lets it
        over a copy of the reader's other value, so its result is that copy and not one of its operands."""
        return len(U[x]) == 1 and not esc[x] and any(mask[p] and held[p] for p in R[U[x][0]])

    def room(k, x):
        """What issuing x, from position k, now changes in the registers held at the positions it passes: [(position,
        change)], or None when one of them would then hold more than the file."""
        frees = [(after(p, k), held[p]) for p in R[x] if held[p] and last[p] == k]
        change = []
        if not frees and not held[x]:
            return change
        for j in range(head, k):
            if not issued[j]:
                c = held[x] - sum(g for end, g in frees if j > end)
                if c > 0 and count[j] + c > most[j]:
                    return None
                if c:
                    change.append((j, c))
        return change

    def group(k, x):
        """The groups x's result gets if it is issued now, or None: it gets none, or its mask's register is taken."""
        if any(mask[p] and held[p] for p in R[x]) and not groups.mask_free():
            return None
        if not held[x]:
            return ()
        ends = [p for p in R[x] if held[p] and last[p] <= k and after(p, k) < 0]
        if any(held[p] != held[x] for p in R[x] if held[p]) or merged(x):
            ends = []                       # an op between two widths, or merged: its result is apart from its operands
        i = bisect.bisect_left(masked, head)
        crosses = not mask[x] and i < len(masked) and masked[i] <= last[x]
        return groups.seat(held[x], ends, 1 if crosses or mask[x] else 0)

    def pick(same):
        """The first op of the order that can be issued now: (index in open_, cycle its unit takes it, changes of the
        registers held, its result's groups)."""
        for i, k in enumerate(open_):
            if k - head > window or k > fences[0]:
                return None
            x = order[k]
            if (k == fences[0] and k != head) or when[x][0] > now:
                continue
            if config[x] and config[x] != config_now and (same or here):
                continue
            r, (_, port, q) = req[x], when[x]
            takes = now
            if r is not None and q and r[4]:
                b, takes = calendar.find_ahead(r, now, max(port, now), q)
                if b != now:
                    continue
            elif r is not None and not calendar.fits(r, now):
                continue
            change = room(k, x) if k != head else ()
            if change is None:
                continue
            seats = group(k, x)
            if seats is None:
                if k == head and stuck[0] == x and stuck[1] >= spill_cycles(x):
                    return i, takes, change, ()
                if k == head:
                    waits.append(x)
                continue
            return i, takes, change, seats
        return None
    for x in order:
        if not wants[x]:
            opened(x)
    out, head, now, here, config_now = [], 0, 0, False, None
    stuck, waits = (None, 0), []            # the first op of the order when it waits for a group, and for how long
    while head < N:
        waits.clear()
        got = pick(True) or (None if here else pick(False))
        if got is None:
            # nothing goes now: the next cycle, or the first one an operand is there in
            t = max(now + 1, min((when[order[k]][0] for k in open_[:window + 1]), default=now))
            if waits:
                x = waits[0]
                left = spill_cycles(x) - (stuck[1] if stuck[0] == x else 0)
                t = min(t, now + max(1, left))
                stuck = (x, (stuck[1] if stuck[0] == x else 0) + t - now)
            now, here = t, False
            continue
        i, takes, change, seats = got
        k = open_.pop(i)
        x = order[k]
        for j, c in change:
            count[j] += c
        issued[k], cycle[x] = True, now
        for p in R[x]:
            if held[p] and last[p] <= k:
                last[p] = after(p, k)
                if last[p] < 0:
                    groups.leave(p)
        for p in [p for p in m["reads"][x] if p in standing and k in standing[p]]:
            if p not in groups.at:
                groups.take(p, groups.seat(m["regs_as_operand"][p], (), 1) or ())
            standing[p].remove(k)
            if not standing[p]:
                groups.leave(p)
        if held[x]:
            groups.take(x, seats)
        r = req[x]
        if r is not None:
            if when[x][2] and r[4]:
                calendar.add_ahead(r, now, takes)
                if takes > now:
                    taken[x] = takes
            else:
                calendar.add(r, now)
            here = True
        config_now = config[x] or config_now
        out.append(x)
        if k == fences[0]:
            fences.pop(0)
        while head < N and issued[head]:
            head += 1
        for s in S[x]:
            wants[s] -= 1
            if not wants[s]:
                opened(s)
        now += span[x] - 1                  # in order: what follows is issued no earlier than its last micro-op
    return out, cycle
