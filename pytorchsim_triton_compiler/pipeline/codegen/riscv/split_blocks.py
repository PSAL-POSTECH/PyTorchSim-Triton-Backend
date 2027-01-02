"""LLVM IR whose blocks of more than BLOCK instructions are cut into blocks that fall through to the next, for llc's
instruction selection alone: it keeps a block's order by taking the last of the ready instructions and compares BLOCK of
these at the most (ScheduleDAGRRList.cpp). Behind it the parts are one block again (`join`), as they are ordered."""
import re
from collections import Counter

BLOCK = 1000

_LABEL = re.compile(r"([\w.]+):")
_INSTRUCTION = re.compile(r"  (?=[^\s\]])(?!.* = phi )")
_PART = re.compile(r"  bb\.(\d+)\.split\d+[ :]")
_SUCCESSORS = "    successors:"
_BLOCK = re.compile(r"%bb\.(\d+)")
_FROM = re.compile(r", %([\w.]+) \](?=,|$)")


def split(ll):
    """`ll` with its long blocks cut. An entry block, which has no label, takes the number behind the arguments'."""
    out, function = [], None
    for line in ll.split("\n"):
        if line.startswith("define "):
            function, block, count, last = [], str(len(re.findall(r"%\d+\b", line))), 0, {}
        if function is None:
            out.append(line)
            continue
        label = _LABEL.match(line)
        if label:
            block, count = label[1], 0
        elif _INSTRUCTION.match(line):
            count += 1
            if count > BLOCK:
                count, last[block] = 1, f"split{len(function)}"
                function += [f"  br label %{last[block]}", "", f"{last[block]}:"]
        function.append(line)
        if line == "}":
            out += [_FROM.sub(lambda m: f", %{last.get(m[1], m[1])} ]", x) if " = phi " in x else x for x in function]
            function = None
    return "\n".join(out)


def join(mir):
    """llc's MIR `mir` with the parts of each block as one again. A part that others branch to stays a block: llc has
    dropped the one before it, which held phis alone, and it is where the loop goes back to."""
    return "\n---".join(_join_function(f) for f in mir.split("\n---"))


def _join_function(mir):
    lines, out, successors, heading = mir.split("\n"), [], None, False
    entered = Counter(b for x in lines if x.startswith(_SUCCESSORS) for b in _BLOCK.findall(x))
    for line in lines:
        if line.startswith("  bb."):
            part = _PART.match(line)
            heading = bool(part and entered[part[1]] == 1 and successors is not None
                           and _BLOCK.findall(out[successors] or "") == [part[1]])
            if heading:
                out[successors] = None
                while out[-1] is not None and not out[-1].strip():
                    out.pop()
                continue
            successors = None
        elif line.startswith(_SUCCESSORS):
            if heading:
                out[successors] = line
                continue
            successors = len(out)
        elif heading and (not line.strip() or line.startswith("    liveins:")):
            continue
        else:
            heading = False
        out.append(line)
    return "\n".join(line for line in out if line is not None)
