"""The instructions of a register-allocated function ordered for the core that runs them. The order the IR gives is
made before the registers are: the spills, the reloads, their addresses and every false dependence of a register given
twice come after it. Between two instructions that stay in place this gives the scalar registers again, so that one is
reused as late as it can be, and places the instructions by a list schedule on the core's in-order issue.

It reads and writes llc's MIR as it stands before llc's last scheduler (PASS). An instruction moves only if everything
it touches is known: its registers (the units' state is one, $sf_vcix_state, so their instructions keep their order;
the vector configuration is two) and the bytes of its memory operands. Any other -- a DMA, a wait, a marker, a call, a
branch, a CSR access, the frame's own -- stays, and nothing passes it."""
import math
import re

from ....dialect.pytorchsim import native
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
        self.vset, self.load = issue["vset_cycles"], math.ceil(core["load_to_use"] or 0)
        self.classes = {c: cycles or 0 for c, (cycles, _) in latency.items()}       # one not stated: ready at once
        self.stated = None not in (self.width, self.valu, self.ports, self.vset)

    def cycles(self, i):
        """The cycles its micro-ops take to issue."""
        rate = {"valu": self.valu, "load": self.ports[0], "store": self.ports[1]}.get(i.kind, self.width)
        return -(-i.micro_ops // rate)

    def latency(self, i):
        if i.kind == "valu":
            return self.classes[i.latency_class] + (self.cycles(i) - 1 if i.late else 0)
        if i.kind == "other":
            return self.classes[i.latency_class] if i.micro_ops else 0
        return {"load": self.load, "vset": self.vset}.get(i.kind, 1)


def _schedule(run, core):
    """(`run` in the order an in-order issue takes it soonest: of the instructions ready, the one the longest path
    leaves from first; the cycles it takes to issue). OrderRun.cpp's scheduleRun."""
    return native().schedule_run(run, [core.latency(i) for i in run], [core.cycles(i) for i in run],
                                 core.width, core.valu, *core.ports)


def _give_registers_again(run, live_after, pool):
    """Each value of `run` in a scalar register of `pool` put in the one of them free for all of its range that has
    been free the longest (OrderRun.cpp's giveRegistersAgain). False when a value rematerialize made finds none; when
    another does, `run` is as it was."""
    changes = native().give_registers_again(run, sorted(pool), live_after, FIRST_NEW)
    for i, defs, uses in changes or ():
        i.rename(defs, uses)
    return changes is not None


def _live_out(blocks, saved):
    """For each block, the registers live at its end: its successors' live-ins and, of the registers `saved` a prologue
    saves, those the rest of the function reads. A caller reads them all, so each is live to a return from where it is
    read back -- or throughout, on a path the prologue is not on (llc saves only where it must)."""
    defs, reads = {}, {}
    for b, (_, _, ins) in blocks.items():
        d, u = set(), set()
        for i in reversed(ins):
            u.difference_update(i.defs)
            u.update(saved.intersection(i.uses))
            d.update(i.defs)
        defs[b], reads[b] = d, u
    entering, before = dict(reads), None
    while entering != before:
        before = entering
        entering = {b: reads[b] | ((set().union(*(before[s] for s in successors)) if successors else saved) - defs[b])
                    for b, (_, successors, _) in blocks.items()}
    return {b: set().union(*(blocks[s][0] | entering[s] for s in successors)) if successors else set(saved)
            for b, (_, successors, _) in blocks.items()}


def _live_after_runs(ins, live):
    """The registers live after each run of `ins` (_runs), when `live` are after them all."""
    live, after = set(live), []
    for k in range(len(ins) - 1, -1, -1):
        if not ins[k].stays and (k + 1 == len(ins) or ins[k + 1].stays):
            after.append(set(live))
        live.difference_update(ins[k].defs)
        live.update(ins[k].uses)
    return after[::-1]


def _function(lines, vlen):
    """({block: (its live-ins, its successors, its instructions)}, [(block or None, the lines before them)])."""
    blocks, layout, b = {}, [], None
    for line in lines:
        label = line.startswith("  bb.") and re.match(r"^  bb\.(\d+)", line)
        if label:
            b = int(label.group(1))
            blocks[b] = (set(), [], [])
            layout.append((b, [line]))
        elif b is None:
            layout.append((None, [line]))
        elif line.startswith(("    liveins:", "    successors:")):
            layout[-1][1].append(line)
            for r in re.findall(r"\$(\w+)", line):
                blocks[b][0].update(registers(r))
            blocks[b][1].extend(int(s) for s in re.findall(r"%bb\.(\d+)", line))
        elif line.startswith("    "):
            blocks[b][2].append(Instruction(line, vlen))
    return blocks, layout


def _order_block(ins, live, pool, core):
    """(the lines of a block's instructions `ins`, ordered between those that stay; the cycles the runs between them
    take); None when a value of rematerialize finds no register."""
    out, cycles, run, after = [], 0, [], iter(_live_after_runs(ins, live))
    for i in [*ins, None]:
        if i is not None and not i.stays:
            run.append(i)
            continue
        if run:
            if not _give_registers_again(run, next(after), pool):
                return None
            ordered, n = _schedule(run, core)
            out += [j.text for j in ordered]
            cycles += n
            run = []
        if i is not None:
            out.append(i.text)
    return out, cycles


def _order_function(blocks, layout, function, vlen, core):
    """The lines of one function's body, each block ordered. A block rematerialize changes is ordered both ways, and is
    as llc allocated it unless that takes longer."""
    everything = [i for _, _, ins in blocks.values() for i in ins]
    saved = {r for i in everything if re.match(r"^\s*frame-setup SD ", i.text) for r in i.uses if r != "x2"}
    # a frame or base pointer: made of the stack pointer, and in no register llc may choose again
    pointers = {r for i in everything if "x2" in i.uses and not i.memory and "renamable" not in i.text.partition(" = ")[0]
                for r in i.defs}
    pool = {r for r in saved - pointers if re.match(r"^x\d+$", r)}.union(_CALLER_SAVED) - {"x1"}
    live, remade = _live_out(blocks, saved), rematerialize(blocks, function, vlen)
    out = []
    for b, head in layout:
        out += head
        if b is None:
            continue
        other = _order_block(remade[b], live[b], pool, core) if b in remade else None
        lines, cycles = _order_block(blocks[b][2], live[b], pool, core)
        out += (other[0] if other and other[1] < cycles else lines) + [""]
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
        lines = _order_function(blocks, layout, name, machine.vlen_bits, core)
        out.append("body:             |\n" + "\n".join(lines) + end + rest)
    return "".join(out)
