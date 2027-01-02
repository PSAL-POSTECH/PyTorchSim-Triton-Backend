"""The stage machine: which stages there are and in what order, and the loop that runs them and says
how the run ended. What each stage does is in the module its STAGE_FN entry names:

  triton-compile       frontend/          kernel -> 1-frontend (a worker process)
  pytorchsim-compile
    target-independent target_independent/  the target-independent passes -> 2-target-independent
    target_specific    target_specific/     the target's PASSES (the vector widths, its lowering, its checks) ->
                                            3-target-specific
    codegen            codegen/             the codegen's PASSES -> 4-codegen, then codegen/<kernel>.elf, kernel.json
  tog (--tog)          tog/                 3-target-specific -> the T layer (passes/tog) -> tog.so, tile types, cycle ELF

Each module's step(ctx) runs its Stage (stage.py), and is imported when its stage runs, so importing this
module loads no MLIR -- `doctor` must work on a toolchain that cannot.

A run a stage stops leaves contract/failure's FILE in the workdir, saying why by the type of what it
raised; any other run leaves none."""
import contextlib
import fnmatch
import gc
import glob
import importlib
import os
import pathlib
import re
import time

from ..contract import failure, machine
from . import stats, timer
from .parallel_stage import take_or_do
from ..contract.stage_error import ExpectIrMismatch, SpadOverflow, StageError
from ..contract.stop import Reason, Refusal
from .stage import Ctx


# --------------------------------------------------------------------------
# The stages and their order
# --------------------------------------------------------------------------
STAGES = ["triton-compile", "pytorchsim-compile"]

STEPS_OF = {"pytorchsim-compile": ["target-independent", "target-specific", "codegen"]}

TOG_STAGES = ["tog"]

TOG_AFTER = {}
"""A --tog stage that reads what a main-chain stage leaves -> that stage: togcheck records the TOG
with the runtime attributes the suite prepares after qemu, so it runs right after that stage."""


def steps():
    """Every step in order -- a stage's own steps, or the stage itself."""
    return [s for st in STAGES for s in STEPS_OF.get(st, [st])]


def stage_of(step):
    """The stage `step` belongs to, or None for one on the --tog branch."""
    return next((st for st in STAGES if step in STEPS_OF.get(st, [st])), None)


def register_stage(name, fn, desc, tog=False, after=None):
    """Add a stage after the compiler's own -- right after `after` when one is named -- or, with
    `tog`, on the branch --tog adds after `codegen`, or right after `after` when the run has it."""
    if tog:
        if name not in TOG_STAGES:
            TOG_STAGES.append(name)
        if after:
            TOG_AFTER[name] = after
    elif name not in STAGES:
        STAGES.insert(STAGES.index(after) + 1 if after else len(STAGES), name)
    STAGE_FN[name] = fn
    STAGE_DESC[name] = desc


# --------------------------------------------------------------------------
# What runs each stage
# --------------------------------------------------------------------------
STAGE_MODULE = {
    "triton-compile": ".frontend.frontend",
    "target-independent": ".target_independent",
    "target-specific": ".target_specific",
    "codegen": ".codegen",
    "tog": ".tog",
}


def stage_module(name):
    """The module that does stage `name`: its step(ctx)."""
    return importlib.import_module(STAGE_MODULE[name], __package__)


def stage_class(name):
    """Stage `name`'s Stage (its PASSES and run), for --list-stages; the target's or the codegen's when the
    machine is named, else None."""
    from ..contract.target import TargetError
    module = stage_module(name)
    try:
        return {"triton-compile": lambda: module.Frontend(),
                "target-independent": lambda: module.TargetIndependent(),
                "target-specific": lambda: importlib.import_module(".target_specific", __package__).target(),
                "codegen": lambda: module.codegen(),
                "tog": lambda: module.Tog()}[name]()
    except TargetError:
        return None


def _run_of(name):
    def run(ctx):
        return stage_module(name).step(ctx)
    return run


STAGE_FN = {name: _run_of(name) for name in STAGE_MODULE}

STAGE_DESC = {
    "triton-compile": "triton kernel -> TTGIR -> linalg/memref/scf.for",
    "pytorchsim-compile": "tts/linalg -> the target's executable: target-independent, target-specific, codegen",
    "target-independent": "the tts-level backend: the target-independent passes",
    "target-specific": "matmul, vcix, xlu, descriptors -> DMA",
    "codegen": "LLVM dialect -> mlir-translate -> llc -> link RISC-V ELF",
    "tog": "the T layer's passes -> the tile-operation-graph (TOG), the tile types, the cycle ELF (--tog)",
}


# --------------------------------------------------------------------------
# expect_ir: the counts a kernel file declares its artifacts hold. A dotted name is counted in
# the parsed artifact: the ops of that name plus the ops carrying an attribute of that name. Any
# other key (a type or an attribute as printed, an assembly mnemonic) is a token of the text.
# --------------------------------------------------------------------------
_WRITTEN_BY = (("1-frontend", "triton-compile"), ("passes/1-frontend/", "triton-compile"),
               ("2-target-independent", "target-independent"), ("passes/2-", "target-independent"),
               ("quality.json", "target-independent"), ("3-target-specific", "target-specific"),
               ("passes/3-", "target-specific"), ("4-codegen", "codegen"), ("passes/4-", "codegen"),
               ("codegen/", "codegen"), ("tog/", "tog"), ("togsim.mlir", "tog"), ("passes/tog/", "tog"))


def _written_by(fname, default):
    """The step that writes artifact `fname`, `default` for one no step here names."""
    return next((step for prefix, step in _WRITTEN_BY if fname.startswith(prefix)), default)


_DUMP = re.compile(r"(passes/[34]-[^/]+)/\d+-(.+)\.mlir$")


def _dumps_of(target_name):
    """{(dump dir, dump name)} that a run lowering with target `target_name` writes: its PASSES' and its codegen's,
    named by the rule that writes them (dump_name), the checks having none."""
    from ..support.passes import dump_name
    from .codegen import codegen_of
    from .target_specific import LAYER_DIR, target_of
    stage = target_of(target_name)
    return ({(LAYER_DIR, dump_name(p)) for p in stage.PASSES if not getattr(p, "CHECK", False)}
            | {(f"passes/4-codegen-{stage.CODEGEN}", dump_name(p)) for p in codegen_of(stage.CODEGEN).PASSES
               if not getattr(p, "CHECK", False)})


def _unchecked_keys(spec):
    """{expect_ir key: why this run does not check it}: a pass dump that another target writes and this run's does
    not, and, on a run whose target is not the machine's accelerator's, every key but a frontend or
    target-independent artifact (the rest state what the accelerator's target leaves) and this run's own dumps."""
    from .target_specific import accelerator_target_name, names, target_name
    mine_name = target_name(machine.subtarget())
    mine = _dumps_of(mine_name)
    others = set().union(*(_dumps_of(n) for n in names())) - mine
    accel = accelerator_target_name()
    out = {}
    for f in _expect_ir(spec):
        m = _DUMP.match(f)
        if m and m.groups() in mine:
            continue
        if m and m.groups() in others:
            out[f] = "names another target's dump"
        elif mine_name != accel and _written_by(f, None) not in ("triton-compile", "target-independent"):
            out[f] = f"states what {accel} leaves"
    return out


def _expect_ir(spec):
    return spec.expect_ir_for(machine.subtarget().name)


def _clear_expect_ir(ctx, todo):
    """Remove the declared artifacts a step in `todo` will write again, so a step that dies before
    writing one is not checked against the previous run's."""
    for fname in _expect_ir(ctx.spec):
        if _written_by(fname, todo[0]) in todo:
            pathlib.Path(ctx.path(fname)).unlink(missing_ok=True)


def _the_artifact_named(workdir, fname):
    path = os.path.join(workdir, fname)
    if os.path.isfile(path):
        return path
    m = re.match(r"(.*/)?\d+-(.+)$", fname)
    if m is None:
        return None
    got = glob.glob(os.path.join(workdir, m.group(1) or "", "*-" + m.group(2)))
    return got[0] if len(got) == 1 else None


_OP_NAME = re.compile(r"[a-z_]\w*(\.[a-z_]\w*)+")


def _count_token(text, key):
    spellings = key if isinstance(key, tuple) else (key,)
    return sum(len(re.findall(r"(?<![\w.])" + re.escape(s) + r"(?![\w.])", text))
               for s in spellings)


def _op_counts_of(path, stage):
    """Name -> count of the ops, then of the attributes, in the `.mlir` artifact at `path`: parsed
    here when this process's MLIR reads it (every artifact but the Triton frontend's own 01 and
    02), else by that Triton, which counts the ops."""
    from . import toolchain
    from collections import Counter

    from ..support.ir_utils import walk
    toolchain.ensure_bindings()
    from mlir.ir import Context, MLIRError, Module
    ctx = Context()
    ctx.allow_unregistered_dialects = True
    with ctx, open(path) as f:
        try:
            module = Module.parse(f.read())
            ops = walk(module.operation)
            return (dict(Counter(o.name for o in ops)),
                    dict(Counter(o.attributes[i].name for o in ops for i in range(len(o.attributes)))))
        except MLIRError:
            pass
    import json
    import subprocess
    import sys
    from .frontend import frontend
    got = subprocess.run([sys.executable, frontend.__file__, "--count-ops", path],
                         env=toolchain.triton_env(), capture_output=True, text=True)
    if got.returncode != 0:
        raise ExpectIrMismatch(stage, f"{path} could not be parsed to count its ops",
                         stderr=got.stderr, artifact=path)
    return json.loads(got.stdout)[path], {}


def _count(text, parsed, key):
    spellings = key if isinstance(key, tuple) else (key,)
    if parsed is not None and all(_OP_NAME.fullmatch(s) for s in spellings):
        ops, attrs = parsed
        return sum(ops.get(s, 0) + attrs.get(s, 0) for s in spellings)
    return _count_token(text, key)


def _spell(op):
    return " or ".join(op) if isinstance(op, tuple) else op


def _check_expect_ir(ctx, stage, done, unfinished=()):
    """The spec's expect_ir counts of the IR written so far, on every target; the keys `_unchecked_keys` names are
    in `done` from the start. `unfinished`: globs of what a stage run in parallel is still writing."""
    if os.environ.get("PYTORCHSIM_COMPILE_IGNORE_EXPECT_IR"):
        return
    for fname, counts in _expect_ir(ctx.spec).items():
        if fname in done or any(fnmatch.fnmatch(fname, glob_) for glob_ in unfinished):
            continue
        path = _the_artifact_named(ctx.workdir, fname)
        if path is None:
            continue
        done.add(fname)
        with open(path) as f:
            text = f.read()
        parsed = _op_counts_of(path, stage) if path.endswith(".mlir") else None
        wrong = [(key, want, got) for key, want in counts.items()
                 for got in [_count(text, parsed, key)] if got != want]
        if wrong:
            raise ExpectIrMismatch(stage, "%s: %s"
                             % (fname, ", ".join(
                                 f"{_spell(op)} is {got}, expect_ir says {want}"
                                 for op, want, got in wrong)),
                             artifact=path)
        ctx.log(f"[expect_ir] {fname}: {len(counts)} count(s) as declared")


# --------------------------------------------------------------------------
# failure.json: why a run stopped, for a caller to act on
# --------------------------------------------------------------------------
FAILURE_KINDS = [
    (SpadOverflow, failure.SPAD_OVERFLOW, ("usage", "budget")),
]


def _get_deliberate_refusal(e):
    """The first Refusal on `e`'s cause chain whose Reason is a decision, not a stage that failed."""
    undecided = (Reason.TRITON_PASS_FAILED, Reason.SPAD_OVERFLOW)
    return next((x for x in _causes(e) if isinstance(x, Refusal) and x.reason is not None
                 and x.reason not in undecided), None)


def _write_failure(ctx, name, e):
    kind, facts = next(((k, f) for t, k, f in FAILURE_KINDS if isinstance(e, t)),
                       (failure.ERROR, ()))
    refusal = _get_deliberate_refusal(e) if kind == failure.ERROR else None
    said = str(e) if isinstance(e, StageError) else f"{type(e).__name__}: {e}"
    held = {fact: getattr(e, fact, None) for fact in ("cmd", "artifact")}
    failure.write(ctx.workdir, getattr(e, "stage", name), failure.REFUSED if refusal else kind, said,
                  **({"reason": refusal.reason.value} if refusal else {}),
                  **{fact: getattr(e, fact) for fact in facts},
                  **{fact: str(v) for fact, v in held.items() if v is not None})


# --------------------------------------------------------------------------
# Driving the stages
# --------------------------------------------------------------------------
GC_AFTER = 100_000


@contextlib.contextmanager
def _rare_gc():
    """The cycle collector runs once GC_AFTER objects are made instead of Python's 700: a compile makes millions that
    live as long as their stage and few cycles, and each run walks those that live."""
    first, *rest = gc.get_threshold()
    gc.set_threshold(max(first, GC_AFTER) if first else 0, *rest)
    try:
        yield
    finally:
        gc.set_threshold(first, *rest)


@_rare_gc()
def run(spec, kernel_path, workdir, from_stage="triton-compile", to_stage=None,
        verbose=False, breakdown=False, tog=False, forks=False):
    """Drive the stages, then leave `timing.json` in the workdir either way. `forks`: this process is the compile's own
    and may fork (parallel_stage.py)."""
    timer.PROF.label = spec.name
    try:
        return _run_stages(spec, kernel_path, workdir, from_stage=from_stage,
                           to_stage=to_stage, verbose=verbose, tog=tog, forks=forks)
    finally:
        timer.PROF.write(os.path.join(os.path.abspath(workdir), timer.FILENAME))
        if breakdown or timer.want_report():
            print()
            print(timer.PROF.report())


def _plan(from_stage, to_stage, tog):
    """The steps this run takes, and whether it is the whole chain."""
    chain = steps()
    first = STEPS_OF.get(from_stage, [from_stage])[0]
    last = STEPS_OF.get(to_stage, [to_stage])[-1] if to_stage else chain[-1]
    todo = chain[chain.index(first):chain.index(last) + 1]
    if tog:
        here = [t for t in TOG_STAGES if TOG_AFTER.get(t) not in todo]
        if "codegen" in todo:
            todo = todo[:todo.index("codegen") + 1] + here + todo[todo.index("codegen") + 1:]
        for t in (t for t in TOG_STAGES if t not in here):
            todo.insert(todo.index(TOG_AFTER[t]) + 1, t)
    return todo, first == chain[0] and to_stage is None


def _run_stages(spec, kernel_path, workdir, from_stage="triton-compile", to_stage=None,
                verbose=False, tog=False, forks=False):
    """The subtarget's target, loaded and made before any stage: one without what every kernel needs (Target's
    abstract members) refuses the run here, naming what it lacks, not in the kernel that first needs it."""
    from .target_specific import target
    _check_expect_stop(spec)
    target(machine.subtarget())
    ctx = Ctx(spec, kernel_path, workdir, verbose=verbose, forks=forks)
    if any(f.startswith("passes/") and not f.startswith("passes/1-") for f in _expect_ir(spec)):
        ctx.dump_passes = True
    open(ctx.log_path, "w").close()
    failure.clear(ctx.workdir)

    todo, whole = _plan(from_stage, to_stage, tog)
    _clear_expect_ir(ctx, todo)
    if "target-independent" in todo:
        pathlib.Path(ctx.path(stats.FILENAME)).unlink(missing_ok=True)

    print(f"kernel   : {spec.name}   ({kernel_path})")
    print(f"workdir  : {ctx.workdir}")
    print(f"stages   : {' -> '.join(todo)}")
    print()

    unchecked = _unchecked_keys(spec)
    checked_ir = set(unchecked)
    for fname, why in sorted(unchecked.items()):
        ctx.log(f"[expect_ir] {fname}: {why}, not checked on this run")
    ahead = None        # the tog stage, begun in parallel with codegen
    try:
        for name in todo:
            st = stage_of(name)
            shown_name = name if st in (None, name) else f"{st}:{name}"
            label = (f"[{STAGES.index(st) + 1}/{len(STAGES)}] {shown_name:<23}"
                     if st else f"[  extra  ] {shown_name:<23}")
            t0 = time.time()
            try:
                with timer.PROF.stage(name):
                    if ctx.forks and name == "codegen" and todo[todo.index(name) + 1:][:1] == ["tog"]:
                        stage_module(name).codegen().prepare(ctx)
                        ahead = stage_module("tog").start_in_parallel(ctx)
                    if name == "tog":
                        artifact = take_or_do(ahead, ctx, lambda: STAGE_FN[name](ctx))
                    else:
                        artifact = STAGE_FN[name](ctx)
                    _check_expect_ir(ctx, name, checked_ir, ahead.writes if ahead and name == "codegen" else ())
            except StageError as e:
                dt = time.time() - t0
                _write_failure(ctx, name, e)
                if _stops_as_declared(spec, name, e):
                    return _report_stopped(spec, label, name, dt, str(e))
                _report_failure(ctx, spec, kernel_path, label, name, dt, e)
                return False
            except Exception as e:  # noqa: BLE001
                dt = time.time() - t0
                _write_failure(ctx, name, e)
                if _stops_as_declared(spec, name, e):
                    return _report_stopped(spec, label, name, dt,
                                           f"{type(e).__name__}: {str(e).splitlines()[0][:200]}")
                _report_failure(ctx, spec, kernel_path, label, name, dt, None)
                return False

            if ahead and name == "codegen":
                ahead.go()
            dt = time.time() - t0
            shown = os.path.relpath(str(artifact), ctx.workdir) if artifact else ""
            print(f"{label} ok    ({dt:.1f}s)  {STAGE_DESC[name]:<45} {shown}")
    finally:
        if ahead:
            ahead.stop()

    return _report_finished(ctx, spec, todo, whole, checked_ir)


def _stops_as_declared(spec, stage, e):
    """Whether `e` at `stage` is the kernel's expect_stop: its step, and the first Refusal on the
    __cause__ chain naming its Reason, or an exception of its dotted class; never an expect_ir count."""
    stop = spec.expect_stop
    if stop is None or isinstance(e, ExpectIrMismatch) or stage != stop.step:
        return False
    chain = list(_causes(e))
    if isinstance(stop.reason, Reason):
        first = next((x for x in chain if isinstance(x, Refusal)), None)
        return first is not None and first.reason is stop.reason
    module, _, name = stop.reason.rpartition(".")
    import importlib
    cls = getattr(importlib.import_module(module), name)
    return any(isinstance(x, cls) for x in chain)


def _causes(e):
    """`e`, then what it was raised from, and so on; __context__ is not a cause and is not followed."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        yield e
        e = e.__cause__


def _check_expect_stop(spec):
    """A kernel's expect_stop names a step this pipeline has."""
    stop = spec.expect_stop
    if stop is not None and stop.step not in STAGE_FN:
        raise ValueError(f"{spec.name}: expect_stop names step {stop.step!r}, which is none of "
                         f"{', '.join(STAGE_FN)}")


def _report_stopped(spec, label, name, dt, said):
    word = ("REFUSED" if spec.expect == "refuse"
            else "BLOCKED" if spec.expect == "blocked" else "OPEN")
    print(f"{label} {word} ({dt:.1f}s)  {STAGE_DESC[name]}")
    print()
    print(f"  {said}")
    print()
    print(f"{word} AS EXPECTED: {spec.expect_why}")
    return True


def _report_failure(ctx, spec, kernel_path, label, name, dt, e):
    """`e` is the StageError, or None for any other exception, whose traceback is printed."""
    print(f"{label} FAIL  ({dt:.1f}s)  {STAGE_DESC[name]}")
    print()
    if e is None:
        import traceback
        traceback.print_exc()
    else:
        if isinstance(e, ExpectIrMismatch):
            print(f"  {ExpectIrMismatch.HEADLINE}: that is the harness's check of the artifact, "
                  "not a stop any kernel declares.")
            print()
        elif spec.expect_stop is not None:
            stop = spec.expect_stop
            seen = next((x for x in _causes(e) if isinstance(x, Refusal)), None)
            want = stop.reason.value if isinstance(stop.reason, Reason) else stop.reason
            print(f"  THIS FILE SAYS {spec.expect}: it stops at {stop.step} for {want}. It stopped "
                  f"at {name} " + (f"for {seen.reason.value}." if seen is not None else
                                   f"on a {type(e).__name__}, which names no Reason."))
            print()
        print(f"  {e}")
        if e.cmd:
            print(f"  command : {e.cmd}")
        if e.artifact:
            print(f"  input   : {e.artifact}")
        if e.stderr:
            print("  stderr  :")
            for line in e.stderr.strip().splitlines()[:20]:
                print(f"    {line}")
    print()
    print(f"  full log: {ctx.log_path}")
    print(f"  resume  : pytorchsim-triton-compiler {kernel_path} --from {name}")


def _report_finished(ctx, spec, todo, whole, checked_ir):
    """Every step passed: say whether that is what the file declares. A file pinning a stage this run did
    not reach is not exercised, so its artifacts are not looked for."""
    unreached = whole and spec.expect_stage and spec.expect_stage not in todo
    missing = [f for f in _expect_ir(spec) if f not in checked_ir] if whole and not unreached else []
    missing = [f for f in missing if _the_artifact_named(ctx.workdir, f) is None]
    if missing:
        print()
        print(f"  expect_ir names {', '.join(missing)}, which this run never "
              f"wrote. Name the artifact the stage prints beside itself.")
        return False

    print()
    if unreached:
        print(f"NOT EXERCISED: this file pins the {spec.expect_stage} stage, which this run "
              f"did not reach (--{'timing' if spec.expect_stage == 'timing' else 'tog'})")
        print(f"  every stage it ran passed; expect={spec.expect!r} was not tested")
        return True
    stop = spec.expect_stop
    if stop is not None and stop.step not in todo:
        print(f"NOT EXERCISED: this file stops at {stop.step}, which this run did not reach")
        print(f"  every stage it ran passed; expect={spec.expect!r} was not tested")
        return True
    from .target_specific import accelerator_target_name, target_name
    accel = accelerator_target_name()
    if spec.expect != "pass" and target_name(machine.subtarget()) != accel:
        failure.write(ctx.workdir, todo[-1], failure.ACCELERATOR_REFUSED, spec.expect_why, accelerator=accel)
        print(f"{accel.upper()}-REFUSED: {spec.expect_why}")
        print(f"  this file's `expect` states what {accel} does, and this target is not judged by it.")
        return True
    if spec.expect == "open":
        print("THE GAP HAS CLOSED, AND EVERY STAGE PASSED")
        print(f"  the file says: {spec.expect_why}")
        print("  drop `expect` -- this is an ordinary kernel now. Until then it fails: what it")
        print("  declares is no longer true.")
        return False
    if spec.expect == "blocked":
        print("THE BLOCK HAS LIFTED, AND EVERY STAGE PASSED")
        print(f"  the file says: {spec.expect_why}")
        print("  drop `expect` -- this is an ordinary kernel now. Until then it fails: what it")
        print("  declares is no longer true.")
        return False
    if spec.expect == "refuse":
        print("EXPECTED A REFUSAL, BUT EVERY STAGE PASSED")
        print(f"  the file says: {spec.expect_why}")
        print("  if that is no longer true, drop `expect` and give it a real "
              "reference.")
        return False
    print("ALL STAGES PASSED")
    return True
