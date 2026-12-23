"""The instructions of a register-allocated function ordered for the core that runs them. The order the IR gives is
made before the registers are: the spills, the reloads, their addresses and every false dependence of a register given
twice come after it. Between two instructions that stay in place this gives the scalar registers again, so that one is
reused as late as it can be, and places the instructions by a list schedule on the core's in-order issue.

It reads and writes llc's MIR as it stands before llc's last scheduler (PASS). An instruction moves only if everything
it touches is known: its registers (the units' state is one, $sf_vcix_state, so their instructions keep their order;
the vector configuration is two) and the bytes of its memory operands. Any other -- a DMA, a wait, a marker, a call, a
branch, a CSR access, the frame's own -- stays, and nothing passes it."""
import bisect
import heapq
import re

from .allocated_mir import Instruction, registers
from .rematerialize import FIRST_NEW, rematerialize

PASS = "postmisched"

_CALLER_SAVED = tuple(f"x{r}" for r in (5, 6, 7, *range(10, 18), 28, 29, 30, 31))


class _Core:
    """What the machine description says of the issue: micro-ops a cycle, in all and of each kind, and the cycles from
    an instruction to a use of what it defines."""

    def __init__(self, machine):
        from ...target_specific.tpu.generic_sched.scheduler import core_model, issue_model, latency_model
        core, issue, latency = core_model(machine)[0], issue_model(machine), latency_model(machine)
        self.width, self.valu, self.ports = core["issue_width"], issue["valu_slots"], issue["spad_ports"]
        self.vset, self.load = issue["vset_cycles"], core["load_to_use"]
        self.vector, self.scalar = latency["vector_add"][0], latency["scalar_int"][0]
        self.stated = None not in (self.width, self.valu, self.ports, self.vset, self.vector, self.scalar)

    def room(self, kind, used):
        left = self.width - sum(used.values())
        if kind == "valu":
            return min(left, self.valu - used["valu"])
        if kind in ("load", "store"):
            loads, stores, both = self.ports
            return min(left, both - used["load"] - used["store"],
                       loads - used["load"] if kind == "load" else stores - used["store"])
        return left

    def cycles(self, i):
        """The cycles its micro-ops take to issue."""
        rate = {"valu": self.valu, "load": self.ports[0], "store": self.ports[1]}.get(i.kind, self.width)
        return -(-i.micro_ops // rate)

    def latency(self, i):
        if i.kind == "valu":
            return (self.vector + (self.cycles(i) - 1 if i.late else 0)) if i.micro_ops else 0
        return {"load": self.load, "vset": self.vset}.get(i.kind, self.scalar)


def _dependences(run, core):
    """For each instruction of `run`, {an earlier one it may not pass: the cycles it issues after that one's first}."""
    before = [{} for _ in run]
    writer, readers, stores, loads = {}, {}, {}, {}

    def after(k, j, cycles):
        if j != k and before[k].get(j, -1) < cycles:
            before[k][j] = cycles

    for k, i in enumerate(run):
        for r in i.uses:
            if r in writer:
                after(k, writer[r], core.latency(run[writer[r]]))
            readers.setdefault(r, []).append(k)
        for r in i.defs:
            if r in writer:
                after(k, writer[r], 1)
            for j in readers.get(r, ()):
                after(k, j, 0)
            writer[r], readers[r] = k, [k] if r in i.uses else []
        for writes, obj, at, size in i.memory:
            for earlier in (stores, loads) if writes else (stores,):
                for other in (earlier if obj is None else {obj, None} & earlier.keys()):
                    for j, start, n in earlier[other]:
                        if obj is None or other is None or n is None or size is None or (
                                at < start + n and start < at + size):
                            after(k, j, 1)
        for writes, obj, at, size in i.memory:
            (stores if writes else loads).setdefault(obj, []).append((k, at, size))
    return before


def _schedule(run, core):
    """`run` in the order an in-order issue takes it soonest: of the instructions ready, the one the longest path
    leaves from first."""
    before = _dependences(run, core)
    behind = [[] for _ in run]
    for k, js in enumerate(before):
        for j, cycles in js.items():
            behind[j].append((k, cycles))
    path = [0] * len(run)
    for j in range(len(run) - 1, -1, -1):
        path[j] = max([core.cycles(run[j])] + [path[k] + cycles for k, cycles in behind[j]])
    waits, ready_at = [len(js) for js in before], [0] * len(run)
    pending = [(0, k) for k in range(len(run)) if not waits[k]]
    ready = {"valu": [], "load": [], "store": [], "other": []}
    slot = lambda k: run[k].kind if run[k].kind in ready else "other"
    cycle, used, order = 0, dict.fromkeys(ready, 0), []
    while len(order) < len(run):
        while pending and pending[0][0] <= cycle:
            k = heapq.heappop(pending)[1]
            heapq.heappush(ready[slot(k)], (-path[k], k))
        best = min(((run[q[0][1]].micro_ops > core.room(kind, used), *q[0], kind)
                    for kind, q in ready.items() if q and core.room(kind, used) > 0), default=None)
        if best is None:
            cycle = cycle + 1 if any(ready.values()) else max(cycle + 1, pending[0][0])
            used = dict.fromkeys(ready, 0)
            continue
        _, _, k, kind = best
        heapq.heappop(ready[kind])
        order.append(run[k])
        first, left = cycle, run[k].micro_ops
        while True:
            n = min(left, core.room(kind, used))
            used[kind] += n
            left -= n
            if not left:
                break
            cycle, used = cycle + 1, dict.fromkeys(ready, 0)
        for s, cycles in behind[k]:
            waits[s] -= 1
            ready_at[s] = max(ready_at[s], first + cycles if cycles else cycle)
            if not waits[s]:
                heapq.heappush(pending, (ready_at[s], s))
    return order


class _Range:
    """A value in a scalar register, from the instruction that defines it to its last use; `bound` to that register
    when it comes from before the run or goes on after it."""
    __slots__ = ("reg", "first", "last", "bound")

    def __init__(self, reg, first, last, bound):
        self.reg, self.first, self.last, self.bound = reg, first, last, bound


def _give_registers_again(run, live_after, pool):
    """Each value of `run` in a scalar register of `pool` put in the one of them free for all of its range that has
    been free the longest. Whether each has one: when a value finds none, `run` is as it was."""
    ranges, now = [], {}
    given = pool.union(r for i in run for r in i.defs if r[0] == "x" and int(r[1:]) >= FIRST_NEW)
    defines, reads = [{} for _ in run], [{} for _ in run]

    def begin(r, first, last, bound):
        now[r] = _Range(r, first, last, bound)
        ranges.append(now[r])

    for k, i in enumerate(run):
        for r in filter(given.__contains__, i.uses):
            if r not in now:
                begin(r, -1, k, True)
            now[r].last = k
            reads[k][r] = now[r]
        for r in filter(given.__contains__, dict.fromkeys(i.defs)):
            begin(r, k, k, False)
            defines[k][r] = now[r]
    for r in pool & live_after:
        if r not in now:
            begin(r, -1, len(run), True)
        now[r].last, now[r].bound = len(run), True
    bound = {r: sorted((g.first, g.last) for g in ranges if g.bound and g.reg == r) for r in pool}
    held = dict.fromkeys(sorted(pool), -1)              # register -> where the last range given it ends
    for g in ranges:
        if g.bound:
            continue
        best = None
        for r in held:
            k = bisect.bisect_right(bound[r], (g.first, len(run) + 1))
            until = max(held[r], bound[r][k - 1][1] if k else -1)
            begun = k and bound[r][k - 1][0] == g.first
            if until <= g.first and not begun and not (k < len(bound[r]) and bound[r][k][0] < g.last):
                best = min(best or (until, r), (until, r))
        if best is None:
            return given == pool
        g.reg = best[1]
        held[g.reg] = max(g.last, g.first + 0.5)        # a value nothing reads still takes it where it is defined
    for i, d, u in zip(run, defines, reads):
        if d or u:
            i.rename({r: g.reg for r, g in d.items()}, {r: g.reg for r, g in u.items()})
    return True


def _live_after_each(blocks):
    """For each block, the registers live after each instruction, from its successors' live-ins."""
    out = {}
    for b, (_, successors, ins) in blocks.items():
        live, after = set().union(*(blocks[s][0] for s in successors)), []
        for i in reversed(ins):
            after.append(frozenset(live))
            live = (live - set(i.defs)) | set(i.uses)
        out[b] = after[::-1]
    return out


def _function(lines, vlen):
    """({block: (its live-ins, its successors, its instructions)}, [(block or None, the lines before them)])."""
    blocks, layout, b = {}, [], None
    for line in lines:
        label = re.match(r"^  bb\.(\d+)", line)
        if label:
            b = int(label.group(1))
            blocks[b] = (set(), [], [])
            layout.append((b, [line]))
        elif b is None:
            layout.append((None, [line]))
        elif re.match(r"^    (liveins|successors):", line):
            layout[-1][1].append(line)
            for r in re.findall(r"\$(\w+)", line):
                blocks[b][0].update(registers(r))
            blocks[b][1].extend(int(s) for s in re.findall(r"%bb\.(\d+)", line))
        elif line.startswith("    "):
            blocks[b][2].append(Instruction(line, vlen))
    return blocks, layout


def _order_function(blocks, layout, core):
    """The lines of one function's body, each block's instructions ordered between those that stay; None when a value
    of rematerialize finds no register."""
    saved = {r for _, _, ins in blocks.values() for i in ins if re.match(r"^\s*frame-setup SD ", i.text) for r in i.uses}
    pool = {r for r in saved if re.match(r"^x\d+$", r)}.union(_CALLER_SAVED) - {"x1", "x2"}
    live = _live_after_each(blocks)
    out = []
    for b, head in layout:
        out += head
        if b is None:
            continue
        run = []
        for i, after in [*zip(blocks[b][2], live[b]), (None, None)]:
            if i is not None and not i.stays:
                run.append(i)
                live_after = after
                continue
            if run and not _give_registers_again(run, live_after, pool):
                return None
            out += [i.text for i in (_schedule(run, core) if len(run) > 1 else run)] + [i.text if i else ""]
            run = []
    return out


def order(mir, machine):
    """The MIR text `mir` with every function's instructions ordered; as it was for a machine that states no issue."""
    # a slot with no place left in the frame: llc prints `noalloc` and refuses to read it
    mir = mir.replace("stack-id: noalloc", "stack-id: default")
    core = _Core(machine)
    if not core.stated:
        return mir
    head, *bodies = re.split(r"(?m)^body: +\|\n", mir)
    out = [head]
    for part in bodies:
        body, end, rest = part.partition("\n...")
        name = re.findall(r"(?m)^name: +(\S+)", out[-1])[-1]
        blocks, layout = _function(body.split("\n"), machine.vlen_bits)
        lines = _order_function(rematerialize(blocks, name, machine.vlen_bits), layout, core)
        if lines is None:
            lines = _order_function(*_function(body.split("\n"), machine.vlen_bits), core)
        out.append("body:             |\n" + "\n".join(lines) + end + rest)
    return "".join(out)
