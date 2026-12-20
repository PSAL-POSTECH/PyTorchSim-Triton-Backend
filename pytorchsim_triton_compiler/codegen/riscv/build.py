"""The ELF QEMU runs: LLVM IR to object, the C driver beside it, the link, and the budgets the
result is held to."""
import collections
import os
import re
import shutil
import subprocess

import yaml

from ...driver import machine
from ... import toolchain
from ...contract import kernel_object
from ...driver import stats
from ...driver.stage import SpadOverflow, StageError, finish_tool, run_tool, start_tool
from ...passes.analysis import lane_moves
from .. import c_driver
from . import wrapper


_LL_ELEM_BITS = {"i8": 8, "i16": 16, "i32": 32, "i64": 64, "i128": 128,
                 "half": 16, "bfloat": 16, "float": 32, "double": 64,
                 "ptr": 64}


_LL_VECTOR = re.compile(r"<(\d+) x ([a-z0-9]+)>")


_ELF_SECTION = re.compile(
    r"^\s*\[\s*\d+\]\s+(?P<name>\S+)\s+\S+\s+[0-9a-f]+\s+"
    r"[0-9a-f]+\s+(?P<size>[0-9a-f]+)", re.MULTILINE)


def _measure_spad(elf, readelf):
    from . import reserve_scratchpad
    r = subprocess.run([readelf, "-SW", elf], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"readelf failed on {elf}: {r.stderr.strip()}")
    for m in _ELF_SECTION.finditer(r.stdout):
        if m.group("name") == reserve_scratchpad.SCRATCHPAD_SECTION:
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
    scratchpad = (t.spad_vaddr, t.spad_vaddr + t.banked_bytes())
    windows = (("the scratchpad window", t.spad_vaddr, t.spad_vaddr + t.banked_bytes()),
               ("the DRAM", t.dram_base, t.dram_base + t.dram_size))
    for m in _LOAD.finditer(r.stdout):
        lo = int(m.group("vaddr"), 16)
        hi = lo + int(m.group("memsz"), 16)
        if lo in scratchpad or lo == hi:
            continue
        for name, a, b in windows:
            if lo < b and a < hi:
                raise StageError(stage, f"a segment at 0x{lo:x}..0x{hi:x} lies in {name}, 0x{a:x}..0x{b:x}, "
                                        f"which the driver maps for itself", artifact=elf)


def _verify_scratchpad_budget(ctx, elf, stage, tag):
    """The ELF's .spad bytes per lane, held to its budget (Subtarget.spad_budget, the double-buffer budget).
    What every dispatch of its TOG states."""
    t = machine.subtarget()
    spad_size, spad_budget = machine.SPAD_SIZE, t.spad_budget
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
            f"budget of {spad_budget} (Subtarget.spad_budget), so this kernel cannot be "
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
    if said is not None:
        raise SpadOverflow(stage, said, usage=usage, budget=budget, artifact=elf)
    if usage:
        ctx.log(f"[{tag}] scratchpad: {usage} bytes/lane of {spad_size}")
    return usage


def _verify_vector_budget(ctx, ll, stage="codegen"):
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


VectorSpills = collections.namedtuple("VectorSpills", "spills reloads")


def _vector_args(remark):
    return {k: int(v) for a in remark.get("Args", []) for k, v in a.items()
            if k in ("NumVectorSpills", "NumVectorReloads")}


def vector_spills(remarks):
    """The vector registers' spills and reloads llc's regalloc remarks count (NumVectorSpills,
    NumVectorReloads; fork L8), as VectorSpills: the sum of each function's SpillReloadCopies. Each
    allocation run reports its whole function, so a function's last run is the one read."""
    with open(remarks) as f:
        found = [r for r in yaml.load_all(f, Loader=_Remark) if r and r.get("Pass") == "regalloc"]
    last = {}
    for r in found:
        if r.get("Name") == "SpillReloadCopies":
            last[r.get("Function")] = _vector_args(r)
    return VectorSpills(sum(a.get("NumVectorSpills", 0) for a in last.values()),
                        sum(a.get("NumVectorReloads", 0) for a in last.values()))


def _check_stack_is_allowed(ctx, asm, usage):
    """The vector spills and reloads llc reported are logged, and allowed where the stack fits above the tiles."""
    with open(asm) as f:
        depth = _get_stack_depth(f.read())
    spilled = vector_spills(asm + ".regalloc.yaml")
    if spilled.spills or spilled.reloads:
        ctx.log(f"[codegen] llc spilled {spilled.spills} vector register group(s) "
                f"and reloads {spilled.reloads}; the stack is "
                f"{depth} bytes over {usage} bytes/lane of tiles in a "
                f"{machine.SPAD_SIZE}-byte bank")
    if usage + depth > machine.SPAD_SIZE:
        raise StageError(
            "codegen",
            f"the kernel's stack, {depth} bytes, does not fit above its tiles, "
            f"{usage} bytes/lane, in a {machine.SPAD_SIZE}-byte bank: the "
            f"device lays the stack on the top of each lane's bank and stops with "
            f"INVALID_SPAD_ACCESS (exit code 200).", artifact=asm)


KERNEL_ALIGNMENT_LOG2 = 12
"""Every function of the kernel module starts on a page: gem5's tile cycles then do not move with the code the
wrapper and its runtime put before it in the link, whatever the instruction cache's line."""


def build_elf(ctx, stage, tag, lowered, ll, obj, asm, wrap_c, elf, single_program=False):
    """LLVM-dialect MLIR -> `(ELF, .spad bytes/lane)`, with the vector and scratchpad budgets checked."""
    run_tool(ctx, stage, [toolchain.MLIR_TRANSLATE, "-mlir-to-llvmir", lowered, "-o", ll])
    _verify_vector_budget(ctx, ll, stage)
    t = machine.subtarget()
    toolchain.check_llc_honours(t)
    common = ["-relocation-model=pic", f"-march={t.llc_march()}", "-O3", "--stack-size-section",
              f"-align-all-functions={KERNEL_ALIGNMENT_LOG2}",
              f"-mattr={t.llc_mattr()}", f"--riscv-v-vector-bits-max={t.vlen_bits}", ll]
    remarks = asm + ".regalloc.yaml"
    regalloc = [f"-pass-remarks-output={remarks}", "-pass-remarks-filter=regalloc"]
    to_obj = [toolchain.LLC, *common, "-filetype=obj", "-o", obj]
    objected = start_tool(ctx, to_obj)
    try:
        run_tool(ctx, stage, [toolchain.LLC, *common, *regalloc, "-o", asm])
    except StageError:
        objected.wait()
        raise
    finish_tool(ctx, stage, objected)
    lane_moves.refuse_lane_moves(obj, stage)

    records = _write_wrapper(ctx, stage, tag, lowered, wrap_c, single_program)

    from . import reserve_scratchpad
    runtime = [*wrapper.runtime_flags(), wrapper.RUNTIME_SOURCE] if records else []
    if not os.path.isfile(toolchain.RISCV_MUSL_SPECS):
        raise StageError(stage, f"the driver links against musl, and there is none at {toolchain.RISCV_MUSL}: "
                                f"run third_party/Coprocessor/setup/setup.sh musl")
    link = [toolchain.RISCV_GCC, *wrapper.libc_flags(toolchain.RISCV_MUSL_SPECS), "-O3",
            f"-march={t.gcc_march()}", f"-mabi={t.gcc_mabi()}",
            wrap_c, *wrapper.placement_flags(t), wrapper.PLACEMENT_SOURCE, *runtime, obj, "-o", elf,
            f"-Wl,--section-start={reserve_scratchpad.SCRATCHPAD_SECTION}"
            f"=0x{t.spad_vaddr:x}",
            f"-Wl,--section-start={reserve_scratchpad.SCRATCHPAD_TOP_SECTION}"
            f"=0x{t.spad_vaddr + t.banked_bytes():x}"]
    run_tool(ctx, stage, link)
    _refuse_overlap(elf, t, stage)

    usage = _verify_scratchpad_budget(ctx, elf, stage, tag)
    return elf, usage


def _write_wrapper(ctx, stage, tag, lowered, wrap_c, single_program):
    """The C driver at `wrap_c`: the kernel's hand-written one, or one generated, refilling the
    poison when reserve_scratchpad.poisoned(`lowered`) says the module carries it -- refused for a
    hand-written one; whether the kernel writes runtime attribute records, which the runtime linked beside it
    takes."""
    from . import reserve_scratchpad
    toolchain.ensure_bindings()
    poisoned = reserve_scratchpad.poisoned(lowered)
    table = None if single_program else c_driver.runtime_attribute_table(lowered)
    override = wrapper.find_override(ctx.kernel_path)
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
            f"{os.path.basename(lowered)} was lowered with {reserve_scratchpad.SCRATCHPAD_POISON_ENV} on, "
            f"and "
            f"{os.path.basename(override)} is a hand-written wrapper that does not refill the "
            f"poison in every lane before every program: lane 0 would start poisoned and the "
            f"rest zero. Lower again with {reserve_scratchpad.SCRATCHPAD_POISON_ENV} unset, or drop the "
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


def _relative_if_present(ctx, name):
    return name if os.path.exists(ctx.path(name)) else None


def _kernel_addr_range(ctx, elf):
    """[start, stop) of the kernel's section, from the two symbols the linker defines for it."""
    from . import reserve_scratchpad
    out = run_tool(ctx, "codegen", [toolchain.RISCV_NM, elf]).stdout
    at = {parts[2]: int(parts[0], 16) for parts in map(str.split, out.splitlines()) if len(parts) == 3}
    start, stop = (at.get(f"__{edge}_{reserve_scratchpad.KERNEL_SECTION}") for edge in ("start", "stop"))
    if start is None or stop is None or stop <= start:
        raise StageError(
            "codegen",
            f"no __start_/__stop_{reserve_scratchpad.KERNEL_SECTION} in the ELF -- cannot tell a device "
            f"the kernel PC range, and without it the vector unit runs single-lane",
            artifact=elf)
    ctx.log(f"[codegen] kernel {ctx.spec.name} at 0x{start:x}..0x{stop:x}")
    return [start, stop]


def build_kernel_object(ctx):
    """The ELF a device runs, linked and checked, and the manifest naming it."""
    os.makedirs(ctx.path("codegen"), exist_ok=True)
    ll = ctx.path("codegen/kernel.ll")
    asm = ctx.path("codegen/kernel.s")
    wrap_c = ctx.path("codegen/wrapper.c")
    obj = ctx.path("codegen/kernel.o")
    elf, usage = build_elf(ctx, "codegen", "stage6",
                           lowered=ctx.path("4-codegen.mlir"),
                           ll=ll, obj=obj, asm=asm, wrap_c=wrap_c,
                           elf=ctx.path(f"codegen/{ctx.spec.name}.elf"))
    _check_stack_is_allowed(ctx, asm, usage)

    manifest = kernel_object.write(
        ctx.workdir, ctx.spec, machine.subtarget(),
        kernel_addr=_kernel_addr_range(ctx, elf),
        scratchpad_bytes_per_lane=usage,
        runtime_attributes=c_driver.runtime_attribute_table(ctx.path("4-codegen.mlir")),
        grid_bound=ctx.grid_bound,
        artifacts={"elf": os.path.relpath(elf, ctx.workdir),
                    "target_specific_ir": _relative_if_present(ctx, "3-target-specific.mlir"),
                    "llvm_ir": os.path.relpath(ll, ctx.workdir),
                    "asm": os.path.relpath(asm, ctx.workdir),
                    "wrapper_c": os.path.relpath(wrap_c, ctx.workdir),
                    "quality": _relative_if_present(ctx, stats.FILENAME)})

    ctx.log(f"[codegen] ELF: {elf}")
    ctx.log(f"[codegen] kernel object: {manifest}")
    return elf
