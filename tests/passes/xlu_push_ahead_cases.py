"""lower_convert_layout pushes every round of a permute before its first pop when the machine states the
cross-lane unit's queue; without it, each pop follows its push and says why.
    python3 tests/passes/xlu_push_ahead_cases.py   exit 0 iff all hold"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import suite_target  # noqa: E402
os.environ.setdefault("PYTORCHSIM_COMPILE_TARGET", suite_target.NAME)
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.pytorchsim_tpu import XluPopOp, XluPushOp  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.xlu import QUEUE_KEY  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.lower_convert_layout import XLU_PIPELINE  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import trip_count  # noqa: E402

KERNEL = os.path.join(ROOT, "tests", "cases", "mechanism", "ops", "ops_cumsum_bool_promoted.py")
# Its move is a permute; the other's are shuffles, whose pushes a queue does not hold back.
PERMUTE = os.path.join(ROOT, "tests", "cases", "mechanism", "gather", "ptr_gather_loop_offset_counted_twice.py")


def _machine(d, queue):
    """The machine file the suite compiles for, copied into `d` stating `queue` or not."""
    import yaml
    src = _target.resolve(os.environ["PYTORCHSIM_COMPILE_TARGET"])
    m = yaml.safe_load(open(src))
    m.setdefault("coprocessor", {}).pop(QUEUE_KEY, None)
    if queue:
        m["coprocessor"][QUEUE_KEY] = queue
    out = os.path.join(d, os.path.basename(src))
    yaml.safe_dump(m, open(out, "w"))
    return out


def _in_order(op):
    """The ops under `op` in the order they run, a loop's as many times as it has trips."""
    for o in [x.operation for region in op.regions for block in region.blocks for x in block.operations]:
        yield o
        for _ in range((trip_count(o) or 1) if o.name in ("affine.for", "scf.for") else 1):
            yield from _in_order(o)


def _lowered(queue, kernel=KERNEL):
    """(the most permute pushes not yet popped, in the order they run, how many pushes there are, why the pass did
    not push ahead or None) -- read off the cross-lane pass's own output."""
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, PYTORCHSIM_COMPILE_TARGET=_machine(d, queue))
        w = os.path.join(d, "w")
        subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"), kernel,
                        "--workdir", w, "--to", "target-specific"], env=env, check=False,
                       capture_output=True)
        out = [f for f in sorted(os.listdir(os.path.join(w, "passes/3-target-specific")))
               if f.endswith("-tpu-lower-convert-layout.mlir")]
        with ir.Context() as ctx, ir.Location.unknown():
            ctx.allow_unregistered_dialects = True
            m = ir.Module.parse(open(os.path.join(w, "passes/3-target-specific", out[0])).read())
            why, pushes, waiting, deepest = None, 0, 0, 0
            for o in _in_order(m.operation):
                if o.name == "func.func" and XLU_PIPELINE in o.attributes:
                    why = ir.StringAttr(o.attributes[XLU_PIPELINE]).value
                push = (o.name == XluPushOp.OPERATION_NAME
                        and ir.StringAttr(o.attributes["mode"]).value in ("permute", "shuffle"))
                if push:
                    pushes, waiting = pushes + 1, waiting + 1
                    deepest = max(deepest, waiting)
                elif o.name == XluPopOp.OPERATION_NAME:
                    waiting = max(0, waiting - 1)
            return deepest, pushes, why


def a_stated_queue_pushes_every_round_first():
    deepest, pushes, why = _lowered(256)
    assert why is None, why
    assert pushes and deepest > 1, (deepest, pushes)


def no_stated_queue_pops_each_round_and_says_why():
    deepest, pushes, why = _lowered(None, PERMUTE)
    assert why and QUEUE_KEY in why, why
    assert pushes and deepest == 1, (deepest, pushes)


def a_queue_smaller_than_the_rounds_still_pushes_every_round_first():
    """ops_cumsum_bool_promoted's permutes push 64 rows into a queue of 16, as wide as the unit takes a
    cycle. Breaks if the permute serialises once its rows outnumber the queue."""
    deepest, pushes, why = _lowered(16)
    assert why is None, why
    assert pushes and deepest > 1, (deepest, pushes)


CASES = [a_stated_queue_pushes_every_round_first, no_stated_queue_pops_each_round_and_says_why,
         a_queue_smaller_than_the_rounds_still_pushes_every_round_first]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
