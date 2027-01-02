"""The ELF QEMU runs: LLVM IR to object, the C driver beside it, the link, and the budgets the
result is held to."""
import os
import re
import shutil

from ....contract import machine
from ... import toolchain
from ....contract import kernel_object
from ....contract.kernel_spec import SCRATCHPAD
from ....contract.scratchpad import PROLOGUE
from ....contract.stage_error import SpadOverflow, StageError
from ...stage import lapper, run_tool
from . import dead_stores, lane_moves, order_allocated, pack_predicates, split_blocks
from .. import KERNEL_LL, c_driver
from . import wrapper


_LL_ELEM_BITS = {"i8": 8, "i16": 16, "i32": 32, "i64": 64, "i128": 128,
                 "half": 16, "bfloat": 16, "float": 32, "double": 64,
                 "ptr": 64}


_LL_VECTOR = re.compile(r"<(\d+) x ([a-z0-9]+)>")


def _refuse_overlap(elf, t, stage):
    """Refuse an ELF the driver cannot lay its memory under: a position-independent one, which the loader may
    place anywhere, or one with a segment besides .spad, .spadargs and .spadtop in the scratchpad window or the DRAM the
    driver maps fixed (address_map) -- whichever libc's start-up was linked in."""
    if not lane_moves.elf_is_executable(elf):
        raise StageError(stage, "the driver is linked position-independent; it is laid at fixed addresses",
                         artifact=elf)
    bank, top = range(t.spad_vaddr, t.spad_vaddr + t.spad_size), t.spad_vaddr + t.banked_bytes()
    windows = (("the scratchpad window", t.spad_vaddr, t.spad_vaddr + t.banked_bytes()),
               ("the DRAM", t.dram_base, t.dram_base + t.dram_size))
    for lo, memsz in lane_moves.load_segments(elf):
        hi = lo + memsz
        if lo in bank or lo == top or lo == hi:
            continue
        for name, a, b in windows:
            if lo < b and a < hi:
                raise StageError(stage, f"a segment at 0x{lo:x}..0x{hi:x} lies in {name}, 0x{a:x}..0x{b:x}, "
                                        f"which the driver maps for itself", artifact=elf)


def _verify_scratchpad_budget(ctx, elf, stage, tag):
    """The ELF's .spad bytes per lane without its scratchpad arguments, which the graph's budget counts, held to the
    kernel's own (Subtarget.spad_budget), and with them to the lane's scratchpad.
    (what every dispatch of its TOG states, the arguments' bytes)."""
    t = ctx.subtarget
    spad_size, spad_budget = machine.SPAD_SIZE, t.spad_budget
    from . import reserve_scratchpad
    usage = lane_moves.section_size(elf, reserve_scratchpad.SCRATCHPAD_SECTION)
    held = lane_moves.section_size(elf, reserve_scratchpad.ARGUMENT_SECTION)
    said = None
    if held > t.resident_lane_bytes:
        raise StageError(stage, f"the scratchpad arguments take {held} bytes/lane, over the {t.resident_lane_bytes} a "
                                f"graph may keep tensors in (Subtarget.resident_lane_bytes)", artifact=elf)
    if usage + held > spad_size and usage <= spad_budget:
        budget, said = spad_size - held, (
            f"scratchpad overflow: the kernel's own tiles take {usage} bytes/lane beside the {held} of its scratchpad "
            f"arguments, and the device maps {spad_size}. Shrink the tile.")
    elif usage > spad_size:
        budget, said = spad_size, (
            f"scratchpad overflow: kernel claims {usage} bytes/lane but the device maps "
            f"only {spad_size} (the machine's vpu_spad_size_kb_per_lane). Shrink the tile.")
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
            f"and retries with a smaller R0_BLOCK). Raise vpu_spad_size_kb_per_lane in the machine file "
            f"only if the tile is genuinely that big.")
    if said is not None:
        raise SpadOverflow(stage, said, usage=usage, budget=budget, artifact=elf)
    if usage:
        ctx.log(f"[{tag}] scratchpad: {usage} bytes/lane of {spad_size}")
    if held:
        ctx.log(f"[{tag}] scratchpad arguments: {held} bytes/lane")
    return usage, held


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


def _check_stack_is_allowed(ctx, obj, usage):
    """The stack must fit above the tiles and the scratchpad arguments, `usage` bytes a lane; it is the deepest frame
    of `obj`'s .stack_sizes."""
    depth = max(lane_moves.stack_sizes(obj), default=0)
    if usage + depth > machine.SPAD_SIZE:
        raise SpadOverflow(
            "codegen",
            f"the kernel's stack, {depth} bytes, does not fit above its tiles, "
            f"{usage} bytes/lane, in a {machine.SPAD_SIZE}-byte bank: the "
            f"device lays the stack on the top of each lane's bank and stops with "
            f"INVALID_SPAD_ACCESS (exit code 200).",
            usage=usage + depth, budget=machine.SPAD_SIZE, artifact=obj)


KERNEL_ALIGNMENT_LOG2 = 12
"""Every function of the kernel module starts on a page: gem5's tile cycles then do not move with the code the
wrapper and its runtime put before it in the link, whatever the instruction cache's line."""


LLC_NO_SEGMENTS = "-lower-interleaved-accesses=false"
"""llc makes no segment load or store: the v6e has none, it interleaves in its registers."""


LLC_SCHEDULE_FLAGS = ("-enable-misched=false", "-enable-post-misched=false", "-pre-RA-sched=source")
"""llc keeps the instructions in the order the IR gives them: the target's schedule passes order them for the core,
which llc's own schedulers, knowing nothing of it, would undo. What llc adds with the registers, order_allocated
places."""


LLC_MOVES_REGISTERS = "-riscv-prefer-whole-register-move"
"""llc copies a vector register whole, as order_allocated counts it. To write a copy with the vector length, llc would
walk back from each one to the vsetvli before its source, and a tile written out is one block with one vsetvli."""


LLC_KEEPS_BLOCKS = "-disable-cgp"
"""llc joins no block to the one before it (split_blocks): CodeGenPrepare would."""


def _rewrite(text):
    """The LLVM IR `text` as the machine does it with less: predicates as bits, no store nothing reads."""
    return dead_stores.drop(pack_predicates.pack(text))


def _compile(ctx, stage, common, ll, obj):
    """LLVM IR -> object: llc until its vectors have their registers, order_allocated's work on the instructions, llc
    until its scalars have theirs, order_allocated's on their reloads, llc's rest."""
    allocated, ordered, rewritten = f"{obj}.allocated.mir", f"{obj}.ordered.mir", f"{obj}.rewritten.ll"
    placed, advanced = f"{obj}.placed.mir", f"{obj}.advanced.mir"
    t = machine.subtarget()
    lap = lapper()
    with open(ll) as f:
        whole = _rewrite(f.read())
    split = split_blocks.split(whole)
    with open(rewritten, "w") as f:
        f.write(split)
    if split != whole:
        common = [*common, LLC_KEEPS_BLOCKS]
    lap("rewrite-llvm-ir")
    if not order_allocated.applies(t):
        run_tool(ctx, stage, [toolchain.LLC, *common, rewritten, "-filetype=obj", "-o", obj])
        return
    run_tool(ctx, stage, [toolchain.LLC, *common, f"-stop-after={order_allocated.PASS}", rewritten, "-o", allocated])
    lap = lapper()
    with open(allocated) as f:
        mir = order_allocated.order(split_blocks.join(f.read()), t)
    with open(ordered, "w") as f:
        f.write(mir)
    lap("order-allocated-instructions")
    run_tool(ctx, stage, [toolchain.LLC, *common, f"-start-before={order_allocated.PASS}",
                          f"-stop-before={order_allocated.PLACED}", ordered, "-o", placed])
    lap = lapper()
    with open(placed) as f:
        mir = order_allocated.advance_reloads(f.read(), t)
    with open(advanced, "w") as f:
        f.write(mir)
    lap("advance-scalar-reloads")
    run_tool(ctx, stage, [toolchain.LLC, *common, f"-start-before={order_allocated.PLACED}", advanced,
                          "-filetype=obj", "-o", obj])


def prepare(ctx, stage="codegen"):
    """What every ELF of this run is built with, made by its first caller: llc checked, and the object of
    tensor_placement.c (ctx.placement_object), the same code for each of them."""
    t = machine.subtarget()
    toolchain.check_llc_honours(t)
    if not os.path.isfile(toolchain.RISCV_MUSL_SPECS):
        raise StageError(stage, f"the driver links against musl, and there is none at {toolchain.RISCV_MUSL}: "
                                f"run third_party/Coprocessor/setup/setup.sh musl")
    if getattr(ctx, "placement_object", None) is None:
        obj = ctx.path("codegen/tensor_placement.o")
        os.makedirs(os.path.dirname(obj), exist_ok=True)
        run_tool(ctx, stage, [*_gcc(t), *wrapper.placement_flags(t), "-c", wrapper.PLACEMENT_SOURCE, "-o", obj])
        ctx.placement_object = obj
    return ctx.placement_object


def _gcc(t):
    """The driver's compiler for the machine `t`, and the flags of every C source of it."""
    return [toolchain.RISCV_GCC, *wrapper.libc_flags(toolchain.RISCV_MUSL_SPECS), "-O3",
            f"-march={t.gcc_march()}", f"-mabi={t.gcc_mabi()}"]


def build_elf(ctx, stage, tag, lowered, ll, obj, wrap_c, elf, single_program=False):
    """LLVM-dialect MLIR -> `(ELF, .spad bytes/lane)`, with the vector and scratchpad budgets checked."""
    if getattr(ctx, "llvm_ir", None) != ll:
        run_tool(ctx, stage, [toolchain.MLIR_TRANSLATE, "-mlir-to-llvmir", lowered, "-o", ll])
    _verify_vector_budget(ctx, ll, stage)
    t = machine.subtarget()
    common = ["-relocation-model=pic", f"-march={t.llc_march()}", "-O3", "--stack-size-section",
              f"-align-all-functions={KERNEL_ALIGNMENT_LOG2}",
              f"-mattr={t.llc_mattr()}", f"--riscv-v-vector-bits-max={t.vlen_bits}", LLC_NO_SEGMENTS,
              LLC_MOVES_REGISTERS, *LLC_SCHEDULE_FLAGS]
    _compile(ctx, stage, common, ll, obj)
    lane_moves.refuse_lane_moves(obj, stage)

    records = _write_wrapper(ctx, stage, tag, lowered, wrap_c, single_program)

    from . import reserve_scratchpad
    runtime = [*wrapper.runtime_flags(), wrapper.RUNTIME_SOURCE] if records else []
    link = [*_gcc(t), wrap_c, prepare(ctx, stage), *runtime, obj, "-o", elf,
            f"-Wl,--section-start={reserve_scratchpad.SCRATCHPAD_SECTION}"
            f"=0x{t.spad_vaddr:x}", *_argument_section(ctx, obj, t),
            f"-Wl,--section-start={reserve_scratchpad.SCRATCHPAD_TOP_SECTION}"
            f"=0x{t.spad_vaddr + t.banked_bytes():x}"]
    run_tool(ctx, stage, link)
    _refuse_overlap(elf, t, stage)

    usage, held = _verify_scratchpad_budget(ctx, elf, stage, tag)
    if not single_program:
        _check_stack_is_allowed(ctx, obj, usage + held)
    return elf, usage


def _argument_section(ctx, obj, t):
    """The link's option that puts the scratchpad arguments' slots behind the tiles of `obj`, on a vector register's
    boundary, where every slot starts; none for a kernel without one."""
    from . import reserve_scratchpad
    if not any(a.memory == SCRATCHPAD for a in getattr(ctx.spec, "args", ())):
        return []
    align, size = t.vlen_bits // 8, lane_moves.section_size(obj, reserve_scratchpad.SCRATCHPAD_SECTION)
    return [f"-Wl,--section-start={reserve_scratchpad.ARGUMENT_SECTION}=0x{t.spad_vaddr + -(-size // align) * align:x}"]


def _write_wrapper(ctx, stage, tag, lowered, wrap_c, single_program):
    """The C driver at `wrap_c`: the kernel's hand-written one, or one generated, refilling the
    poison when reserve_scratchpad.poisoned(`lowered`) says the module carries it -- refused for a
    hand-written one; whether the kernel writes runtime attribute records, which the runtime linked beside it
    takes."""
    from . import reserve_scratchpad
    toolchain.ensure_bindings()
    from ....support.ir_utils import module_facts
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
    prologue = PROLOGUE in module_facts(lowered)[1]
    if override and prologue:
        raise StageError(
            stage,
            f"{os.path.basename(override)} is a hand-written wrapper, and it does not run {PROLOGUE}, which moves "
            f"the arguments the kernel's scalar instructions read to their memory.", artifact=override)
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
                                 poisoned=poisoned, runtime_attributes=table, prologue=prologue))
    ctx.log(f"[{tag}] generated wrapper (see {os.path.basename(wrap_c)} "
            f"for the assumed ABI)" + (", refilling the .spad poison" if poisoned else ""))
    return bool(table)


def _relative_if_present(ctx, name):
    return name if os.path.exists(ctx.path(name)) else None


def _kernel_addr_range(ctx, elf):
    """[start, stop) of the kernel's section, from the two symbols the linker defines for it."""
    from . import reserve_scratchpad
    at = lane_moves.symbol_values(elf)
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
    ll = ctx.path(KERNEL_LL)
    wrap_c = ctx.path("codegen/wrapper.c")
    obj = ctx.path("codegen/kernel.o")
    elf, usage = build_elf(ctx, "codegen", "stage6",
                           lowered=ctx.path("4-codegen.mlir"),
                           ll=ll, obj=obj, wrap_c=wrap_c,
                           elf=ctx.path(f"codegen/{ctx.spec.name}.elf"))
    manifest = kernel_object.write(
        ctx.workdir, ctx.spec, machine.subtarget(),
        kernel_addr=_kernel_addr_range(ctx, elf),
        scratchpad_bytes_per_lane=usage,
        runtime_attributes=c_driver.runtime_attribute_table(ctx.path("4-codegen.mlir")),
        grid_bound=ctx.grid_bound,
        artifacts={"elf": os.path.relpath(elf, ctx.workdir),
                    "target_specific_ir": _relative_if_present(ctx, "3-target-specific.mlir")})

    ctx.log(f"[codegen] ELF: {elf}")
    ctx.log(f"[codegen] kernel object: {manifest}")
    return elf
