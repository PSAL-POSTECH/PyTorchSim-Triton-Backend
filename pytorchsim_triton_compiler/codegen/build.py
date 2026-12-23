"""The ELF QEMU runs: LLVM IR to object, the C driver beside it, the link, and the budgets the
result is held to."""
import collections
import os
import re
import shutil
import subprocess

import yaml

from ..driver import machine
from .. import toolchain
from ..contract import kernel_object
from ..driver import stats
from ..driver.stage import SpadOverflow, SpillNotAllowed, StageError, finish_tool, run_tool, start_tool
from ..passes.analysis import lane_moves
from . import wrapper


_LL_ELEM_BITS = {"i8": 8, "i16": 16, "i32": 32, "i64": 64, "i128": 128,
                 "half": 16, "bfloat": 16, "float": 32, "double": 64,
                 "ptr": 64}


_LL_VECTOR = re.compile(r"<(\d+) x ([a-z0-9]+)>")


_ELF_SECTION = re.compile(
    r"^\s*\[\s*\d+\]\s+(?P<name>\S+)\s+\S+\s+[0-9a-f]+\s+"
    r"[0-9a-f]+\s+(?P<size>[0-9a-f]+)", re.MULTILINE)


def _measure_spad(elf, readelf):
    from ..passes.conversion import pytorchsim_to_llvm
    r = subprocess.run([readelf, "-SW", elf], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"readelf failed on {elf}: {r.stderr.strip()}")
    for m in _ELF_SECTION.finditer(r.stdout):
        if m.group("name") == pytorchsim_to_llvm.SPAD_SECTION:
            return int(m.group("size"), 16)
    return 0


_LOAD = re.compile(r"^\s*LOAD\s+0x[0-9a-f]+\s+0x(?P<vaddr>[0-9a-f]+)\s+0x[0-9a-f]+\s+0x[0-9a-f]+\s+"
                   r"0x(?P<memsz>[0-9a-f]+)", re.MULTILINE)


def _refuse_overlap(elf, t, stage):
    """Refuse an ELF the driver cannot lay its memory under: a position-independent one, which the loader may
    place anywhere, or one with a segment besides .spad and .spadtop in the scratchpad window or the DRAM the
    driver maps fixed (address_map) -- whichever libc's start-up was linked in."""
    r = subprocess.run([toolchain.RISCV_READELF, "-hlW", elf], capture_output=True, text=True)
    if r.returncode != 0:
        raise StageError(stage, f"readelf failed on {elf}: {r.stderr.strip()}", artifact=elf)
    if not re.search(r"^\s*Type:\s+EXEC\b", r.stdout, re.MULTILINE):
        raise StageError(stage, "the driver is linked position-independent; it is laid at fixed addresses",
                         artifact=elf)
    spad = (t.spad_vaddr, t.spad_vaddr + t.banked_bytes())
    windows = (("the scratchpad window", t.spad_vaddr, t.spad_vaddr + t.banked_bytes()),
               ("the DRAM", t.dram_base, t.dram_base + t.dram_size))
    for m in _LOAD.finditer(r.stdout):
        lo = int(m.group("vaddr"), 16)
        hi = lo + int(m.group("memsz"), 16)
        if lo in spad or lo == hi:
            continue
        for name, a, b in windows:
            if lo < b and a < hi:
                raise StageError(stage, f"a segment at 0x{lo:x}..0x{hi:x} lies in {name}, 0x{a:x}..0x{b:x}, "
                                        f"which the driver maps for itself", artifact=elf)


def _check_spad_image(elf, t, stage):
    """The scratchpad slots' global (pytorchsim_to_llvm.SPAD_IMAGE_SYMBOL), where the module has one, at the
    machine's scratchpad address: the address every slot's constant was made from."""
    from ..passes.conversion import pytorchsim_to_llvm
    r = subprocess.run([toolchain.RISCV_READELF, "-sW", elf], capture_output=True, text=True)
    if r.returncode != 0:
        raise StageError(stage, f"readelf failed on {elf}: {r.stderr.strip()}", artifact=elf)
    for line in r.stdout.splitlines():
        f = line.split()
        if len(f) >= 8 and f[7] == pytorchsim_to_llvm.SPAD_IMAGE_SYMBOL and int(f[1], 16) != t.spad_vaddr:
            raise StageError(stage, f"{f[7]} is linked at 0x{int(f[1], 16):x}, not at the scratchpad's "
                                    f"0x{t.spad_vaddr:x} its slots' addresses were made from", artifact=elf)


def _check_spad_budget(ctx, elf, stage, tag):
    """The ELF's .spad bytes per lane, held to its budget (contract/copy_node.budget): the whole bank for a
    kernel a copy node holds an operand of, else the double-buffer budget. What every dispatch of its TOG states."""
    from ..contract import copy_node
    from ..passes.transforms import plan_copy_node
    custom = ctx.path("09-custom.mlir")
    holds = os.path.isfile(custom) and bool(plan_copy_node.held_args(custom))
    t = machine.subtarget()
    spad_size, spad_budget = machine.SPAD_SIZE, copy_node.budget(t.spad_size, t.spad_buffers, holds)
    try:
        usage = _measure_spad(elf, toolchain.RISCV_READELF)
    except RuntimeError as e:
        raise StageError(stage, f"could not measure .spad usage: {e}", artifact=elf) from e
    said = None
    if usage > spad_size:
        budget, said = spad_size, (
            f"scratchpad overflow: kernel claims {usage} bytes/lane but the device maps "
            f"only {spad_size} (--scratchpad-size). Raise PYTORCHSIM_COMPILE_SPAD_SIZE or shrink "
            f"the tile.")
    elif usage > spad_budget:
        budget, said = spad_budget, (
            f"scratchpad usage {usage} bytes/lane exceeds the "
            f"budget of {spad_budget} (contract/copy_node.budget), so this kernel cannot be "
            f"double buffered on the subtarget. THERE ARE TWO SHAPES OF THIS and "
            f"the buffer count tells them apart: a handful of globals means ONE "
            f"of them is wrong -- dump the memref.globals and look for a tile "
            f"banked on a unit axis, which lands the whole thing in one lane and "
            f"reserves it in every lane -- while dozens of globals at a few KB "
            f"each means the TILE is too big for what the kernel fuses, and the "
            f"caller that chose the block size is the one that can fix it "
            f"(PyTorchSim's Inductor route reads usage and budget from failure.json "
            f"and retries with a smaller R0_BLOCK). Raise PYTORCHSIM_COMPILE_SPAD_SIZE only if "
            f"the tile is genuinely that big.")
    else:
        budget, said = _residents_window(ctx.spec, t, usage, holds)
    if said is not None:
        raise SpadOverflow(stage, said, usage=usage, budget=budget, artifact=elf)
    if usage:
        ctx.log(f"[{tag}] scratchpad: {usage} bytes/lane of {spad_size}")
    return usage


def _residents_window(spec, t, usage, holds):
    """(budget, why) when no address leaves the kernel's `usage` bytes a lane clear of the residents it copies,
    however the launch packs them -- kernel_object.refuse_residents checks the launch's own; else (None, None)."""
    regions = kernel_object.resident_regions(kernel_object.resident_entries(spec, t))
    held = sum(r["bytes_per_lane"] for r in regions)
    budget = 0 if holds else (t.spad_size - held) // t.spad_buffers
    if not regions or usage <= budget:
        return None, None
    why = ("a copy node holds an operand of it, which takes the whole bank" if holds else
           f"{t.spad_buffers} in flight do not fit under them in a bank of {t.spad_size}")
    return budget, f"scratchpad usage {usage} bytes/lane beside residents of {held} bytes/lane: {why}"


def _check_vector_budget(ctx, ll, stage="binary"):
    budget = machine.VLEN_BITS * machine.ISA_MAX_LMUL
    with open(ll) as f:
        text = f.read()
    text = re.sub(r"(shufflevector\b[^\n]*?), <\d+ x i32> [^\n]*", r"\1", text)
    worst = {}
    for n, elem in _LL_VECTOR.findall(text):
        bits = _LL_ELEM_BITS.get(elem)
        if bits is None:
            continue
        total = int(n) * bits
        if total > budget:
            worst[f"<{n} x {elem}>"] = total
    if worst:
        shown = "; ".join(
            f"{v} needs {b} bits (LMUL {b // machine.VLEN_BITS})"
            for v, b in sorted(worst.items(), key=lambda kv: -kv[1])[:3])
        raise StageError(
            stage,
            f"a vector is wider than one instruction can reach: {shown}. The "
            f"budget is VLEN {machine.VLEN_BITS} x LMUL {machine.ISA_MAX_LMUL} = "
            f"{budget} bits. The element count is chosen against the type a "
            f"chain STARTS with (legalize) and spent "
            f"against the widest type it reaches, so a widening op after the "
            f"choice is what usually does this.",
            artifact=ll)


_CFA = re.compile(r"\.cfi_def_cfa_offset\s+(\d+)|\.cfi_escape[^#\n]*#\s*sp\s*\+"
                  r"\s*(\d+)(?:\s*\+\s*(\d+)\s*\*\s*vlenb)?")


def _get_stack_depth(text):
    depth = 0
    for m in _CFA.finditer(text):
        got = (int(m.group(1)) if m.group(1) else int(m.group(2))
               + int(m.group(3) or 0) * machine.VLEN_BITS // 8)
        depth = max(depth, got)
    return depth


class _Remark(yaml.CSafeLoader):
    """llc's -pass-remarks-output: one tagged mapping (!Missed, !Passed, !Analysis) per remark, read by
    libyaml (the pure-Python SafeLoader took seconds over a large kernel's remarks)."""


for _tag in ("!Missed", "!Passed", "!Analysis", "!Failure", "!AnalysisFPCommute", "!AnalysisAliasing"):
    _Remark.add_constructor(_tag, lambda loader, node: loader.construct_mapping(node, deep=True))


_READ = {}


def _regalloc_remarks(remarks):
    """The regalloc remarks in the file `remarks`, parsed once per version of it."""
    st = os.stat(remarks)
    key = (os.path.realpath(remarks), st.st_mtime_ns, st.st_size)
    if key not in _READ:
        with open(remarks) as f:
            _READ[key] = [r for r in yaml.load_all(f, Loader=_Remark) if r and r.get("Pass") == "regalloc"]
    return _READ[key]


def _spills_and_reloads(remarks):
    """The spills and reloads the register allocator reports for the whole module: the sum of every
    function's SpillReloadCopies remark (the per-loop remarks repeat parts of it)."""
    total = 0
    for r in _regalloc_remarks(remarks):
        if r.get("Name") == "SpillReloadCopies":
            for arg in r.get("Args", []):
                total += int(arg.get("NumSpills", 0)) + int(arg.get("NumReloads", 0))
    return total


VectorSpills = collections.namedtuple("VectorSpills", "spills reloads loops dots outside")


def _vector_args(remark):
    return {k: int(v) for a in remark.get("Args", []) for k, v in a.items()
            if k in ("NumVectorSpills", "NumVectorReloads")}


def read_places(remarks):
    """The vector registers' spills and reloads llc's regalloc remarks count (NumVectorSpills,
    NumVectorReloads; fork L8), as VectorSpills: the module's spills and reloads, from each function's
    SpillReloadCopies; by location, from its per-line BlockSpillReloadCopies, the loops' own ops and the
    matmul streams carrying pytorchsim-legalize-vectors's LOOP_FILE and matmul.DOT_FILE ({loop number: its
    spills and reloads}, {matmul number: ...}); and how many neither names. Each allocation run reports its
    whole function and ends in that function's SpillReloadCopies, so a function's last run is the one read."""
    from ..passes.utils.matmul import DOT_FILE
    from ..passes.transforms.legalize_vectors import LOOP_FILE
    lines, last = {}, {}
    for r in _regalloc_remarks(remarks):
        fn = r.get("Function")
        if r.get("Name") == "BlockSpillReloadCopies":
            lines.setdefault(fn, []).append(r)
        elif r.get("Name") == "SpillReloadCopies":
            last[fn] = (_vector_args(r), lines.pop(fn, []))
    spills = reloads = named = 0
    loops, dots = {}, {}
    for whole, run in last.values():
        spills += whole.get("NumVectorSpills", 0)
        reloads += whole.get("NumVectorReloads", 0)
        for r in run:
            args, at = _vector_args(r), r.get("DebugLoc") or {}
            spilled = args.get("NumVectorSpills", 0) + args.get("NumVectorReloads", 0)
            kind = {LOOP_FILE: "loop", DOT_FILE: "dot"}.get(at.get("File"))
            if not spilled or kind is None:
                continue
            n = int(at["Line"])
            into = loops if kind == "loop" else dots
            into[n] = into.get(n, 0) + spilled
            named += spilled
    return VectorSpills(spills, reloads, loops, dots, max(0, spills + reloads - named))


def narrowable(ctx, loops, dots):
    """The places llc names for a spill that a narrower width may relieve: a loop or a matmul stream
    wider than one register the retry has not found its width does nothing for (ctx.spill_kept)."""
    out = {("loop", n): k for n, k in loops.items() if ctx.loop_lmul.get(n, ctx.lmul) > 1}
    out.update({("dot", n): k for n, k in dots.items() if ctx.dot_widths.get(n, 1) > 1})
    return {p: k for p, k in out.items() if p not in ctx.spill_kept}


def _check_stack_is_allowed(ctx, asm, obj, usage):
    """A spill a narrower loop or matmul stream may relieve is handed to the retry, which times the
    build and narrows those places while that takes fewer cycles (driver.compiler._judge_spills). What no
    narrowing relieves is allowed where the stack fits, as any spill is."""
    with open(asm) as f:
        text = f.read()
    spilled = read_places(asm + ".regalloc.yaml")
    stores, loads = spilled.spills, spilled.reloads
    depth = _get_stack_depth(text)
    fits = usage + depth <= machine.SPAD_SIZE
    if stores or loads:
        ctx.log(f"[binary] llc spilled {stores} vector register group(s) "
                f"and reloads {loads} at LMUL {ctx.lmul}; the stack is "
                f"{depth} bytes over {usage} bytes/lane of tiles in a "
                f"{machine.SPAD_SIZE}-byte bank")
        loops, dots, outside = spilled.loops, spilled.dots, spilled.outside
        relieve = narrowable(ctx, loops, dots)
        if not relieve and (loops or dots or outside):
            ctx.log(f"[binary] spills no narrower loop or stream relieves: loops {loops or 'none'}, "
                    f"streams {dots or 'none'}, where neither is named {outside}")
        if ctx.loops_settled and fits:
            ctx.log("[binary] the widths are settled and the one-trip loops promoted: the spills stay")
        elif not fits or relieve:
            err = SpillNotAllowed(
                "binary",
                f"llc spilled {stores} vector register group(s) "
                + ("even at LMUL 1" if ctx.lmul == 1 else f"at LMUL {ctx.lmul}"),
                artifact=obj)
            err.loops, err.dots, err.outside = sorted(loops), sorted(dots), outside
            err.loop_spills, err.dot_spills = loops, dots
            ctx.log(f"[binary] loops that spill or reload: {loops or 'none located'}; matmul "
                    f"streams: {dots or 'none located'}; where neither is named: {outside}")
            if not fits:
                ctx.log("[binary] spill not allowed: the stack does not fit above the tiles")
                raise err
            ctx.log("[binary] a narrower loop or matmul stream may relieve them: the retry judges")
            ctx.spills = err
    if not fits:
        raise StageError(
            "binary",
            f"the kernel's stack, {depth} bytes, does not fit above its tiles, "
            f"{usage} bytes/lane, in a {machine.SPAD_SIZE}-byte bank: the "
            f"device lays the stack on the top of each lane's bank and stops with "
            f"INVALID_SPAD_ACCESS (exit code 200).", artifact=asm)


FIXED_ORDER = "pytorchsim.fixed_order"
"""A module attribute: the order of the module's ops is a scheduler's (targets/tpu/generic_sched), so llc builds
it with its own instruction schedulers off (FIXED_ORDER_LLC) rather than reordering what was placed."""

SPAD_ADDRESS_LLC = ("-riscv-use-rematerializable-movimm=true",)
"""A scratchpad address is a constant (pytorchsim_to_llvm.reserve_spad_storage) of two instructions: as llc's
rematerializable pseudo, the register allocator makes it again at each use rather than spilling it."""

FIXED_ORDER_LLC = ("-enable-misched=false", "-enable-post-misched=false")



def _order_tokens(text, asm):
    """The instructions of an LLVM module (`asm` False) or of llc's assembly (True) whose order the check below
    compares, in the order of the text: a unit's instruction as ("unit", its VCIX form, its opcode), and the vector
    float arithmetic that is one instruction either side -- add and subtract (one class: llc writes a subtract of a
    constant as an add), multiply, divide, maximum, minimum. Loads, stores and moves are not compared: llc's
    spills, reloads and copies are among them."""
    import re
    out = []
    if asm:
        unit = re.compile(r"^\s*sf\.vc\.([a-z.]+)\s+(-?\d+)")
        arith = (("vfadd.", "addsub"), ("vfsub.", "addsub"), ("vfrsub.", "addsub"), ("vfmul.", "mul"),
                 ("vfdiv.", "div"), ("vfrdiv.", "div"), ("vfmax.", "max"), ("vfmin.", "min"))
        fused = ("vfmacc.", "vfnmacc.", "vfmsac.", "vfnmsac.", "vfmadd.", "vfnmadd.", "vfmsub.", "vfnmsub.")
        for line in text.splitlines():
            got = unit.match(line)
            if got:
                out.append(("unit", got.group(1), int(got.group(2))))
                continue
            word = line.split(None, 1)[0] if line.strip() else ""
            if word.startswith(fused):
                out += ["mul", "addsub"]        # a fused multiply-add stands for the two (-fp-contract)
                continue
            for prefix, cls in arith:
                if word.startswith(prefix):
                    out.append(cls)
                    break
        return out
    unit = re.compile(r"@llvm\.riscv\.sf\.vc\.([a-z.]+?)\.se\.[^(]*\(i64 (-?\d+)")
    arith = re.compile(r"= (fadd|fsub|fmul|fdiv)\b[^<=]*<")
    call = re.compile(r"@llvm\.(maxnum|maximum|maximumnum|minnum|minimum|minimumnum|fmuladd|fma)\.v")
    for line in text.splitlines():
        got = unit.search(line)
        if got:
            out.append(("unit", got.group(1), int(got.group(2))))
            continue
        got = arith.search(line)
        if got:
            out.append({"fadd": "addsub", "fsub": "addsub", "fmul": "mul", "fdiv": "div"}[got.group(1)])
            continue
        got = call.search(line)
        if got:
            name = got.group(1)
            out += ["mul", "addsub"] if name in ("fmuladd", "fma") else ["max" if name.startswith("max") else "min"]
    return out


def _common_in_order(a, b):
    """The length of the longest common subsequence of two token lists (bit-parallel: Hyyro's recurrence)."""
    where = {}
    for i, x in enumerate(a):
        where[x] = where.get(x, 0) | (1 << i)
    full = (1 << len(a)) - 1
    v = full
    for y in b:
        u = v & where.get(y, 0)
        v = ((v + u) | (v - u)) & full
    return len(a) - bin(v).count("1")


def check_fixed_order(ctx, ll, asm):
    """Whether llc kept the order a scheduler placed (FIXED_ORDER): the unit instructions and the vector float
    arithmetic of the module llc was given (`ll`, whose order is the scheduler's) against those of its assembly
    (`asm`), in the order of the two texts. Logs how many are not where the order has them -- the longer of the two
    sequences less their longest common subsequence -- and returns {"placed", "built", "unit", "mismatch",
    "unit_mismatch"}. It reports; it refuses nothing: llc lays the blocks of a function out in its own order, so a
    count above zero is a difference to look at, not a proof of a reordering inside a block."""
    with open(ll) as f:
        want = _order_tokens(f.read(), asm=False)
    with open(asm) as f:
        got = _order_tokens(f.read(), asm=True)
    unit_want = [t for t in want if isinstance(t, tuple)]
    unit_got = [t for t in got if isinstance(t, tuple)]
    out = {"placed": len(want), "built": len(got), "unit": len(unit_want),
           "mismatch": max(len(want), len(got)) - _common_in_order(want, got),
           "unit_mismatch": max(len(unit_want), len(unit_got)) - _common_in_order(unit_want, unit_got)}
    ctx.log(f"[binary] fixed order: {out['unit']} unit instructions placed, {len(unit_got)} in the assembly, "
            f"{out['unit_mismatch']} not in the placed order; with the vector float arithmetic {out['placed']} "
            f"placed, {out['built']} in the assembly, {out['mismatch']} not in the placed order")
    return out


KERNEL_ALIGNMENT_LOG2 = 12
"""Every function of the kernel module starts on a page: gem5's tile cycles then do not move with the code the
wrapper and its runtime put before it in the link, whatever the instruction cache's line."""


FMA_KEY = "tpu_vpu_fp_fma"
"""The coprocessor key that says whether the vector unit has a float fused multiply-add (0: no, as the v6e)."""


def _fuses_fp(spec, t):
    """Whether llc may fuse a float multiply and the add of its product: the kernel allows it (fp_fusion, as
    Triton's enable_fp_fusion does) and the machine has the instruction (FMA_KEY; unstated, it has)."""
    return getattr(spec, "fp_fusion", True) and bool(int(t.cp.get(FMA_KEY, 1)))


SOURCE_ORDER_FLAGS = ("-enable-misched=false", "-pre-RA-sched=source")
"""llc's flags for a module that states schedule_vpu_loads.SOURCE_ORDER: its instructions in the order the IR
gives them, which llc's own scheduler, knowing nothing of the core, would undo."""


def _source_order(lowered):
    """llc's scheduling flags for the module at `lowered`; none when there is no such file."""
    from ..passes.utils.ir_utils import module_facts
    from ..targets.tpu.schedule_vpu_loads import SOURCE_ORDER
    stated = os.path.exists(lowered) and module_facts(lowered)[0].get(SOURCE_ORDER)
    return list(SOURCE_ORDER_FLAGS) if stated else []


def build_elf(ctx, stage, tag, lowered, ll, obj, asm, wrap_c, elf,
              single_program=False, rotated=None, chose=None):
    """LLVM-dialect MLIR -> `(ELF, .spad bytes/lane)`, with the vector and scratchpad budgets
    checked; `rotated` the loop rotation another build chose, else chosen here and put in `chose`."""
    run_tool(ctx, stage, [toolchain.MLIR_TRANSLATE, "-mlir-to-llvmir", lowered, "-o", ll])
    # A loop as scf.for leaves it is tested at its head, so its preheader branches around it and
    # llc's vsetvli insertion, finding the vector state unknown there (a TOG marker or a DMA is
    # inline asm), sets it again in every iteration; rotated, the loop gets it once before.
    # Rotation lifts values into the preheader and can cost registers: when the register allocator
    # reports more spills and reloads for the rotated loops than for the loops as they were, the
    # loops as they were are kept, at this LMUL, rather than the kernel going back to a narrower one.
    plain = ll + ".unrotated"
    shutil.copy(ll, plain)
    run_tool(ctx, stage, [toolchain.OPT, "-S", "-passes=loop-rotate", plain, "-o", ll])
    _check_vector_budget(ctx, ll, stage)
    t = machine.subtarget()
    toolchain.check_llc_honours(t)
    common = ["-relocation-model=pic", f"-march={t.llc_march()}", "-O3", "--stack-size-section",
              f"-align-all-functions={KERNEL_ALIGNMENT_LOG2}",
              *(["-fp-contract=fast"] if _fuses_fp(ctx.spec, t) else []),
              *_source_order(lowered),
              f"-mattr={t.llc_mattr()}", f"--riscv-v-vector-bits-max={t.vlen_bits}", *SPAD_ADDRESS_LLC, ll]
    from ..targets.tpu import generic_sched
    fixed = False
    if generic_sched.enabled(t):    # only that scheduler sets FIXED_ORDER: the default build reads nothing more
        from ..passes.lower import module_states
        if module_states(lowered, FIXED_ORDER):
            fixed = True
            common += [f for f in FIXED_ORDER_LLC if f not in common]    # llc takes an option once
    remarks = asm + ".regalloc.yaml"
    regalloc = [f"-pass-remarks-output={remarks}", "-pass-remarks-filter=regalloc"]
    if rotated is False:
        shutil.copy(plain, ll)
    to_obj = [toolchain.LLC, *common, "-filetype=obj", "-o", obj]
    objected = start_tool(ctx, to_obj)
    try:
        run_tool(ctx, stage, [toolchain.LLC, *common, *regalloc, "-o", asm])
    except StageError:
        objected.wait()
        raise
    spilled = _spills_and_reloads(remarks) if rotated is None else 0
    keep_rotated = rotated is not False
    if spilled:
        objected.wait()
        kept = ll + ".rotated"
        shutil.copy(ll, kept)
        built = [(p, p + ".rotated") for p in (asm, remarks)]
        for p, k in built:
            os.replace(p, k)
        shutil.copy(plain, ll)
        run_tool(ctx, stage, [toolchain.LLC, *common, *regalloc, "-o", asm])
        unrotated = _spills_and_reloads(remarks)
        if unrotated < spilled:
            keep_rotated = False
            ctx.log(f"[binary] the rotated loops spill and reload {spilled} times, the loops as they "
                    f"were {unrotated}; the loops as they were are kept")
        else:
            shutil.copy(kept, ll)
        for p, k in built:
            if keep_rotated:
                os.replace(k, p)
            else:
                os.remove(k)
    if chose is not None:
        chose["rotated"] = keep_rotated
    if fixed:
        # the module is in the order its scheduler placed: did llc keep it (ll is the one asm was built from,
        # rotated or not, by now)
        ctx.unit_schedule.setdefault("order_checks", []).append(
            dict(check_fixed_order(ctx, ll, asm), build=os.path.basename(asm)))
    if keep_rotated == (rotated is not False):
        finish_tool(ctx, stage, objected)
    else:
        objected.wait()
        run_tool(ctx, stage, to_obj)
    lane_moves.refuse_lane_moves(obj, stage)

    records = _write_wrapper(ctx, stage, tag, lowered, wrap_c, single_program)

    from ..passes.conversion import pytorchsim_to_llvm
    runtime = [*wrapper.runtime_flags(), wrapper.RUNTIME_SOURCE] if records else []
    if not os.path.isfile(toolchain.RISCV_MUSL_SPECS):
        raise StageError(stage, f"the driver links against musl, and there is none at {toolchain.RISCV_MUSL}: "
                                f"run third_party/Coprocessor/setup/setup.sh musl")
    if pytorchsim_to_llvm.copies_residents(lowered):
        runtime += [*wrapper.resident_flags(t), wrapper.RESIDENT_SOURCE]
    link = [toolchain.RISCV_GCC, *wrapper.libc_flags(toolchain.RISCV_MUSL_SPECS), "-O3",
            f"-march={t.gcc_march()}", f"-mabi={t.gcc_mabi()}",
            wrap_c, *wrapper.placement_flags(t), wrapper.PLACEMENT_SOURCE, *runtime, obj, "-o", elf,
            f"-Wl,--section-start={pytorchsim_to_llvm.SPAD_SECTION}"
            f"=0x{t.spad_vaddr:x}",
            f"-Wl,--section-start={pytorchsim_to_llvm.SPAD_TOP_SECTION}"
            f"=0x{t.spad_vaddr + t.banked_bytes():x}"]
    run_tool(ctx, stage, link)
    _refuse_overlap(elf, t, stage)
    _check_spad_image(elf, t, stage)

    usage = _check_spad_budget(ctx, elf, stage, tag)
    return elf, usage


def _write_wrapper(ctx, stage, tag, lowered, wrap_c, single_program):
    """The C driver at `wrap_c`: the kernel's hand-written one, or one generated, refilling the
    poison when convert_pytorchsim_to_llvm.poisoned(`lowered`) says the module carries it -- refused for a
    hand-written one; whether the kernel writes runtime attribute records, which the runtime linked beside it
    takes."""
    from ..passes.conversion import pytorchsim_to_llvm
    toolchain.ensure_bindings()
    poisoned = pytorchsim_to_llvm.poisoned(lowered)
    table = None if single_program else runtime_attribute_table(lowered)
    override = wrapper.find_override(ctx.kernel_path)
    if override and pytorchsim_to_llvm.copies_residents(lowered):
        raise StageError(
            stage,
            f"{os.path.basename(override)} is a hand-written wrapper, and the kernel copies residents whose "
            f"addresses it does not set.", artifact=override)
    if override and single_program:
        raise StageError(
            stage,
            f"{os.path.basename(override)} is a hand-written wrapper, and it "
            f"runs the whole launch grid. The cycle binary times ONE tile, so "
            f"using it would multiply every count by the grid, and generating "
            f"one instead would ignore whatever the override exists to say. "
            f"Write a single-program wrapper for this kernel, or drop the "
            f"override.", artifact=override)
    if override and table:
        raise StageError(
            stage,
            f"{os.path.basename(override)} is a hand-written wrapper, and the kernel records runtime "
            f"attributes into a record file it does not open.", artifact=override)
    if override and poisoned:
        raise StageError(
            stage,
            f"{os.path.basename(lowered)} was lowered with {pytorchsim_to_llvm.SPAD_POISON_ENV} on, "
            f"and "
            f"{os.path.basename(override)} is a hand-written wrapper that does not refill the "
            f"poison in every lane before every program: lane 0 would start poisoned and the "
            f"rest zero. Lower again with {pytorchsim_to_llvm.SPAD_POISON_ENV} unset, or drop the "
            f"override.",
            artifact=override)
    if override:
        shutil.copyfile(override, wrap_c)
        ctx.log(f"[{tag}] using hand-written wrapper {override}")
        return False
    with open(wrap_c, "w") as f:
        f.write(wrapper.generate(ctx.spec, machine.subtarget(), single_program=single_program,
                                 poisoned=poisoned, runtime_attributes=table))
    ctx.log(f"[{tag}] generated wrapper (see {os.path.basename(wrap_c)} "
            f"for the assumed ABI)" + (", refilling the .spad poison" if poisoned else ""))
    return bool(table)


def runtime_attribute_table(lowered):
    """The attribute table the lowered module at `lowered` states (pytorchsim-lower-runtime-attributes's
    TABLE), or None."""
    import json
    from ..passes.transforms.lower_runtime_attributes import TABLE
    from ..passes.utils.ir_utils import module_facts
    toolchain.ensure_bindings()
    attrs = module_facts(lowered)[0]
    return json.loads(attrs[TABLE]) if TABLE in attrs else None


def _relative_if_present(ctx, name):
    return name if os.path.exists(ctx.path(name)) else None


def _kernel_addr_range(ctx, elf):
    """[start, stop) of the kernel's section, from the two symbols the linker defines for it."""
    from ..passes.conversion import pytorchsim_to_llvm
    out = run_tool(ctx, "binary", [toolchain.RISCV_NM, elf]).stdout
    at = {parts[2]: int(parts[0], 16) for parts in map(str.split, out.splitlines()) if len(parts) == 3}
    start, stop = (at.get(f"__{edge}_{pytorchsim_to_llvm.KERNEL_SECTION}") for edge in ("start", "stop"))
    if start is None or stop is None or stop <= start:
        raise StageError(
            "binary",
            f"no __start_/__stop_{pytorchsim_to_llvm.KERNEL_SECTION} in the ELF -- cannot tell a device "
            f"the kernel PC range, and without it the vector unit runs single-lane",
            artifact=elf)
    ctx.log(f"[binary] kernel {ctx.spec.name} at 0x{start:x}..0x{stop:x}")
    return [start, stop]


def _decide_without_records(ctx, lowered):
    """The spill check, and the retry it may ask for, on the lowering with no runtime attribute
    records (lower.NO_RECORDS), the timed binary's kind of build; the loop rotation it chose and its
    spills and reloads, or None for a kernel with no records."""
    if not os.path.exists(lowered):
        return None
    tag, chose = "11-no-records", {}
    asm, obj = ctx.path(f"{tag}.s"), ctx.path(f"{tag}.o")
    _, usage = build_elf(ctx, "binary", "stage6", lowered=lowered, ll=ctx.path(f"{tag}.ll"), obj=obj,
                         asm=asm, wrap_c=ctx.path(f"{tag}-wrapper.c"), elf=ctx.path(f"{tag}.elf"),
                         chose=chose)
    _check_stack_is_allowed(ctx, asm, obj, usage)
    got = read_places(asm + ".regalloc.yaml")
    return chose["rotated"], got.spills + got.reloads


def _check_record_spills(ctx, asm, usage, decided):
    """The ELF with the record calls under the decision the build without them made: the vector
    groups llc keeps across a call are spilled to the stack the device lays on the bank top, allowed where
    that stack fits above the tiles -- the timed binary has no calls -- and refused by name where not."""
    got = read_places(asm + ".regalloc.yaml")
    with open(asm) as f:
        depth = _get_stack_depth(f.read())
    more = got.spills + got.reloads - decided
    if more > 0:
        ctx.log(f"[binary] the runtime attribute record calls add {more} vector spills and reloads "
                f"(record-free build {decided}, this one {got.spills + got.reloads}); the stack is "
                f"{depth} bytes over {usage} bytes/lane of tiles in a {machine.SPAD_SIZE}-byte bank")
    if usage + depth > machine.SPAD_SIZE:
        raise StageError(
            "binary",
            f"the runtime attribute record calls make the kernel's stack {depth} bytes, which does "
            f"not fit above its tiles, {usage} bytes/lane, in a {machine.SPAD_SIZE}-byte bank; the "
            f"build without them fits", artifact=asm)


def _one_decision(ctx, no_records):
    """The widths the functional ELF, the build its spills were judged on and the cycle binary's source
    (09-custom.mlir) were all lowered at; refused by name where any two differ."""
    from ..passes import widths
    stated = {"10-lowered.mlir (the functional ELF's)": widths.read(ctx.path("10-lowered.mlir"))}
    if os.path.exists(ctx.path(no_records)):
        stated[f"{no_records} (the spill decision's)"] = widths.read(ctx.path(no_records))
    stated["09-custom.mlir (the cycle binary's)"] = widths.read(ctx.path("09-custom.mlir"))
    try:
        return widths.refuse_unless_same(stated)
    except widths.WidthsDiffer as e:
        raise StageError("binary", str(e), artifact=ctx.path("10-lowered.mlir")) from e


def build_kernel_object(ctx):
    """The ELF a device runs, linked and checked, and the manifest naming it. A kernel with runtime
    attribute records is judged on the build without them, whose decision its ELF takes."""
    from ..passes.lower import NO_RECORDS
    ll = ctx.path("11-kernel.ll")
    asm = ctx.path("11-kernel.s")
    wrap_c = ctx.path("11-wrapper.c")
    obj = ctx.path("11-kernel.o")
    decided = _decide_without_records(ctx, ctx.path(NO_RECORDS))
    elf, usage = build_elf(ctx, "binary", "stage6",
                           lowered=ctx.path("10-lowered.mlir"),
                           ll=ll, obj=obj, asm=asm, wrap_c=wrap_c,
                           elf=ctx.path(f"11-{ctx.spec.name}.elf"),
                           rotated=None if decided is None else decided[0])
    if decided is None:
        _check_stack_is_allowed(ctx, asm, obj, usage)
    else:
        _check_record_spills(ctx, asm, usage, decided[1])
    built_at = _one_decision(ctx, NO_RECORDS)

    with open(asm) as f:
        stack = _get_stack_depth(f.read())
    manifest = kernel_object.write(
        ctx.workdir, ctx.spec, machine.subtarget(), stack=stack,
        kernel_addr=_kernel_addr_range(ctx, elf),
        spad_bytes_per_lane=usage,
        runtime_attributes=runtime_attribute_table(ctx.path("10-lowered.mlir")),
        widths=built_at, grid_bound=ctx.grid_bound,
        artifacts={"elf": os.path.basename(elf),
                    "post_vcix_ir": _relative_if_present(ctx, "09-custom.mlir"),
                    "llvm_ir": os.path.basename(ll),
                    "asm": os.path.basename(asm),
                    "wrapper_c": os.path.basename(wrap_c),
                    "quality": _relative_if_present(ctx, stats.FILENAME)})

    ctx.log(f"[binary] ELF: {elf}")
    ctx.log(f"[binary] kernel object: {manifest}")
    return elf
