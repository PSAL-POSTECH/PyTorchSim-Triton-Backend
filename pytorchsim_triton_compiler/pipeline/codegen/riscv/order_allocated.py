"""The instructions of a register-allocated function ordered for the core that runs them. The order the IR gives is
made before the registers are: the spills, the reloads, their addresses and every false dependence of a register given
twice come after it. Between two instructions that stay in place this gives the scalar registers again, so that one is
reused as late as it can be, and places the instructions by a list schedule on the core's in-order issue; and it makes
at its readers what need not be kept in a register or spilled, where the block is then the shorter (Rematerialize.cpp);
it moves values to other vector registers, so that fewer instructions wait for one to be free (GiveGroupsAgain.cpp); and
it places the vsetvlis anew.

It reads and writes llc's MIR as it stands before llc's last scheduler (PASS). An instruction moves only if everything
it touches is known: its registers (a unit's state is one, so its instructions keep their order;
the vector configuration is two) and the bytes of its memory operands. Any other -- a DMA, a wait, a marker, a call, a
branch, a CSR access, the frame's own -- stays, and nothing passes it.

The work is dialect/src/lib/OrderAllocated.cpp's, and holds no Python lock; what the machine states is read here."""
import math
import re

from ....dialect.pytorchsim import native

PASS = "postmisched"
# The vsetvlis the core's function unit pool takes at once: Coprocessor examples/tpu/gem5/vpu_config.py builds two such
# units in each of two vector groups. No key of the machine file states them.
VECTOR_CONFIG_UNITS = 4


_SPILL = re.compile(
    r"^(\s+)(?:((?:renamable )?)\$v(\d+)m(\d) = VL\dRE(\d+)_V|VS(\d)R_V ((?:killed )?(?:renamable )?)\$v(\d+)m\d,) "
    r"(killed )?(?:renamable )?(\$x\d+) :: \((load|store) \(<vscale x 1 x s(\d+)>\) (from|into) (@\S+\.vspill)"
    r"(?: \+ (\d+))?((?:,| ).*|\))$")


def split_spills(mir, vlen, width):
    """Each spill and reload of a register group wider than `width` in pieces of `width`, each with its address: the
    order below then places a piece where a memory slot is free, and the first reader waits for no other piece. A piece no
    instruction of the block has written since its last value died holds nothing: it is neither stored nor read back."""
    group = lambda r: f"$v{r}m{width}" if width > 1 else f"$v{r}"
    out, empty, slots = [], set(), {}      # registers that hold nothing; (object, offset) of a piece -> whether it does
    for line in mir.split("\n"):
        if line.startswith("  bb."):
            empty, slots = set(range(32)), {}
        elif line.startswith("    liveins:"):
            for a, b in re.findall(r"\$v(\d+)(?:m(\d))?\b", line):
                empty -= set(range(int(a), int(a) + int(b or 1)))
            out.append(line)
            continue
        m = _SPILL.match(line) if ".vspill" in line else None
        n = int(m[4] or m[6]) if m else 0
        if n <= width or int(m[12]) != 64 * n:
            out.append(line)
            if "$v" in line:
                _follow(line, empty)
            if m and m[11] == "store":
                for q in range(0, 32 * n, 32):
                    slots.pop((m[14], int(m[15] or 0) + q), None)
            continue
        first, at, step, x = int(m[3] or m[8]), int(m[15] or 0), width * vlen // 8, m[10]
        for k in range(n // width):
            last = k == n // width - 1
            if k:
                out.append(f"{m[1]}{x} = ADDI killed {x}, {step}")
            address = f"killed {x}" if last and m[9] else x
            offset = f" + {at + k * step}" if at + k * step else ""
            memory = f" :: ({m[11]} (<vscale x 1 x s{64 * width}>) {m[13]} {m[14]}{offset}{m[16]}"
            reg, those = group(first + k * width), set(range(first + k * width, first + (k + 1) * width))
            key = (m[14], at + k * step)
            if m[11] == "store":
                slots[key] = those <= empty
            if slots.get(key):
                empty |= those
                continue
            empty -= those
            out.append(f"{m[1]}{m[2]}{reg} = VL{width}RE{m[5]}_V {address}{memory}" if m[11] == "load" else
                       f"{m[1]}VS{width}R_V {m[7]}{reg}, {address}{memory}")
        if not m[9]:
            out.append(f"{m[1]}{x} = ADDI killed {x}, {-step * (n // width - 1)}")
        if m[7] and "killed" in m[7]:
            empty |= set(range(first, first + n))
    return "\n".join(out)


def _follow(line, empty):
    """`empty` after the instruction `line`: what it kills holds nothing, what it writes does."""
    text = line.split(" :: ")[0]
    left, eq, right = text.partition(" = ")
    span = lambda s, what: [r for a, b in re.findall(what + r"(?:renamable )?\$v(\d+)(?:m(\d))?\b", s)
                            for r in range(int(a), int(a) + int(b or 1))]
    empty.update(span(right if eq else text, "killed "))
    if eq:
        empty.difference_update(span(left, "(?:early-clobber )?"))
    empty.difference_update(span(text, "implicit-def (?:early-clobber )?"))


_HI = re.compile(r"^\s+(?:renamable )?\$(x\d+) = AUIPC target-flags\(riscv-pcrel-hi\) (@[\w.$]+)(?: \+ (\d+))?, pre-instr-symbol <mcsymbol (\S+)>")
_LO = re.compile(r"^(\s+)((?:renamable )?)\$(x\d+) = ADDI (?:killed )?(?:renamable )?\$(x\d+), target-flags\(riscv-pcrel-lo\) <mcsymbol (\S+)>\s*$")
_ADD = re.compile(r"^\s+(?:renamable )?\$(x\d+) = ADDI (?:killed )?(?:renamable )?\$(x\d+), (-?\d+)\s*$")
_WRITES = re.compile(r"implicit-def (?:dead )?(?:early-clobber )?(?:renamable )?\$(x\d+)")
_FIRST = re.compile(r"^\s+(?:dead )?(?:early-clobber )?(?:renamable )?\$(x\d+) = ")


def near_addresses(mir):
    """An address within an add's reach of one a register still holds, of the same object: made from that one by the add
    alone, without the auipc of its own."""
    lines = mir.split("\n")
    count, hi = {}, {}
    for i, l in enumerate(lines):
        for sym in set(re.findall(r"<mcsymbol (\S+?)>", l)):
            count[sym] = count.get(sym, 0) + 1
        m = _HI.match(l)
        if m:
            hi[m[4]] = (i, m[2], int(m[3] or 0), m[1])
    held = {}                              # register -> (object, offset)
    for i, l in enumerate(lines):
        if not l.startswith("    ") or "INLINEASM" in l or "PseudoCALL" in l:
            held = {}
            continue
        m = _LO.match(l)
        if m and m[5] in hi:
            at, obj, off, of = hi[m[5]]
            best = None
            for r, (o, a) in held.items():
                if o == obj and -2048 <= off - a <= 2047 and (best is None or abs(off - a) < abs(off - best[1])):
                    best = (r, a)
            if best and count[m[5]] == 2 and of == m[4]:
                lines[i] = f"{m[1]}{m[2]}${m[3]} = ADDI ${best[0]}, {off - best[1]}"
                lines[at] = None
            held.pop(m[3], None)
            held[m[3]] = (obj, off)
            continue
        a = _ADD.match(l)
        if a and a[2] in held:
            obj, off = held[a[2]]
            held[a[1]] = (obj, off + int(a[3]))
            continue
        d = _FIRST.match(l)
        if d:
            held.pop(d[1], None)
        for r in _WRITES.findall(l):
            held.pop(r, None)
    return "\n".join(l for l in lines if l is not None)


def order(mir, machine):
    """The MIR text `mir` with every function's instructions ordered; as it was for a machine that states no issue."""
    from ...target_specific.tpu.generic_sched.scheduler import core_model, issue_model, latency_model
    # a slot with no place left in the frame: llc prints `noalloc` and refuses to read it
    mir = mir.replace("stack-id: noalloc", "stack-id: default")
    core, issue, latency = core_model(machine)[0], issue_model(machine), latency_model(machine)
    width, valu, ports, vset = core["issue_width"], issue["valu_slots"], issue["spad_ports"], issue["vset_cycles"]
    scalars, load = issue["scalar_ints"], issue["load_commit"]
    if None in (width, valu, ports, vset, scalars, load):
        return mir
    loads, stores, accesses = ports
    classes = {c: cycles or 0 for c, (cycles, _) in latency.items()}        # one not stated: ready at once
    mir = split_spills(mir, machine.vlen_bits, stored_at_once(machine))
    mir = native().order_allocated(mir, machine.vlen_bits, width=width, valu=valu, loads=loads, stores=stores,
                                   accesses=accesses, scalars=scalars, vsets=VECTOR_CONFIG_UNITS, load=load,
                                   load_use=min(load, math.ceil(core["load_to_use"])), valu_stages=issue["valu_stages"],
                                   vset=vset, classes=classes, **_units(machine))
    return near_addresses(mir)


def stored_at_once(machine):
    """The registers of the widest group (1, 2, 4 or 8) the scratchpad's ports store in one cycle."""
    from ...target_specific.tpu.generic_sched.scheduler import issue_model
    ports = issue_model(machine)["spad_ports"]
    return max(g for g in (1, 2, 4, 8) if g <= max(1, ports[1])) if ports else 8


def _units(machine):
    """The units an instruction names one of, on the machine whose cross-lane units are numbered (the declarations of
    generic_sched/units/mxu.py and xlu.py), and the cycles a register's bytes take to leave a cross-lane unit."""
    cross = int(machine.cp.get("tpu_xlu_units", 0))
    if not cross:
        return {"matrix": 0, "cross_lane": 0, "cross_lane_register": 0}
    register = machine.vlen_bits // 8 * machine.vector_lanes
    return {"matrix": int(machine.cp.get("tpu_mxu_units", 1)), "cross_lane": cross,
            "cross_lane_register": math.ceil(register / int(machine.cp["tpu_xlu_bytes_per_cycle"]))}
