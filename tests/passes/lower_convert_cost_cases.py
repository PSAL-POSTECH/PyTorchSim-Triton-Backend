"""lower_convert_layout prices a copy of a fresh DMA load both ways: as its XLU move,
and as that load's extra chunks into the copy's destination; the cheaper one is what it emits.
    python3 tests/passes/lower_convert_cost_cases.py        exit 0 iff every case holds"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import suite_target  # noqa: E402
os.environ.setdefault("PYTORCHSIM_COMPILE_TARGET", suite_target.NAME)
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_convert_layout, lower_dma  # noqa: E402,F401
from pytorchsim_triton_compiler.support.descriptor import read_delinearization  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

_MOD = """
module attributes {{"ttg.threads-per-warp" = 128 : i32}} {{
  func.func @k(%x: memref<{n}xf32>) {{
    %c0 = arith.constant 0 : index
    %b = memref.alloc() {{alignment = 64 : i64}} : memref<{kv}x{g}x{d}xf32, 1>
    %c = memref.alloc() {{alignment = 64 : i64}} : memref<128x{d}xf32, 1>
    "pytorchsim.transfer"(%x, %c0, %b, %c0, %c0) <{{direction = #pytorchsim<direction load>,
        dram_arg = 0 : i64,
        dram_strides = [{d}, 0, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}}>
        : (memref<{n}xf32>, index, memref<{kv}x{g}x{d}xf32, 1>, index, index) -> ()
    "pytorchsim.convert_layout"(%b, %c) <{{dst_perm = array<i64: 0, 1>, src_perm = array<i64: 0, 1, 2>}}>
        : (memref<{kv}x{g}x{d}xf32, 1>, memref<128x{d}xf32, 1>) -> ()
    memref.dealloc %b : memref<{kv}x{g}x{d}xf32, 1>
    memref.dealloc %c : memref<128x{d}xf32, 1>
    return
  }}
}}"""


HOLD = 27    # cycles a DMA load holds the engine, on the machine these cases state


def _lowered(g, d):
    """gqa's repeat of each of 128 / g kv rows g times, d wide, through lower-convert-layout: (the moves,
    the cut transfers' chunks, the transfers' destination shapes)."""
    from mlir.ir import MemRefType, Module
    from pytorchsim_triton_compiler.contract import target
    from pytorchsim_triton_compiler.driver import machine
    said = target.load(os.environ["PYTORCHSIM_COMPILE_TARGET"]).as_dict()
    machine._LAZY.clear()
    machine._LAZY["SUBTARGET"] = target.parse(dict(said, dma_load_latency_cycles=HOLD), "<case>")
    kv = 128 // g
    m = Module.parse(_MOD.format(n=kv * d, kv=kv, g=g, d=d))
    moves, lower_one = [], lower_convert_layout._lower_one_xlu_move

    def record(*args):
        moves.append(args)
        return lower_one(*args)
    lower_convert_layout._lower_one_xlu_move = record
    try:
        lower_convert_layout.run(m, subtarget=machine.subtarget())
    finally:
        lower_convert_layout._lower_one_xlu_move = lower_one
    ops = list(walk(m.operation))
    moves = len(moves)
    tx = [o for o in ops if o.name == "pytorchsim.transfer"]
    cut = [read_delinearization(o) for o in tx]
    return moves, cut, [list(MemRefType(o.operands[2].type).shape) for o in tx]


def a_copy_its_load_does_in_fewer_cycles_becomes_that_load():
    """g = 16, d = 64: the load into the [128, 64] destination is 8 chunks, 7 * 27 cycles more, and
    the move 394 cycles. Breaks if lower-convert-layout always moves a copy."""
    moves, cut, shapes = _lowered(16, 64)
    assert moves == 0 and shapes == [[128, 64]] and cut[0] is not None, (moves, cut, shapes)


def a_copy_the_unit_moves_in_fewer_cycles_stays_a_move():
    """g = 4, d = 64: 32 chunks, 31 * 27 cycles more, against a move of 202. Breaks if a copy whose
    source one plain load fills is folded into it whatever it costs."""
    moves, cut, shapes = _lowered(4, 64)
    assert moves == 1 and shapes == [[32, 4, 64]] and cut == [None], (moves, cut, shapes)


RATE_KEY = "tpu_xlu_bytes_per_cycle"
KERNEL = os.path.join(ROOT, "tests", "cases", "mechanism", "ops", "ops_xlu_all_gather_i64.py")


def _moves_on(rate_times):
    """(moves, cut transfers) in KERNEL's IR after lower-convert-layout, compiled for the suite's machine with
    its RATE_KEY `rate_times` as high: a move is one pop of the unit's, each copy of this kernel one pop."""
    import subprocess
    import tempfile
    import yaml
    from pytorchsim_triton_compiler.contract import target
    with tempfile.TemporaryDirectory() as d:
        src = target.resolve(os.environ["PYTORCHSIM_COMPILE_TARGET"])
        m = yaml.safe_load(open(src))
        m["dma_load_latency_cycles"] = HOLD
        m["coprocessor"][RATE_KEY] = int(m["coprocessor"][RATE_KEY]) * rate_times
        machine = os.path.join(d, os.path.basename(src))
        yaml.safe_dump(m, open(machine, "w"))
        w = os.path.join(d, "w")
        subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"), KERNEL,
                        "--workdir", w, "--to", "target-specific", "--dump-passes"], check=False,
                       capture_output=True, env=dict(os.environ, PYTORCHSIM_COMPILE_TARGET=machine))
        ir = open(os.path.join(w, "passes", "3-target-specific", "03-tpu-lower-convert-layout.mlir")).read()
    return ir.count("pytorchsim_tpu.xlu.pop"), ir.count("delinearize = ")


def a_faster_unit_keeps_the_moves_its_machine_folds_into_the_load():
    """ops_xlu_all_gather_i64's three copies are each a load's chunks at the machine's own XLU rate, and
    moves once the unit is 16 times as fast. Breaks if the move's cost stops reading the rate, or if no
    rate makes a move cheaper than the chunks."""
    got = {times: _moves_on(times) for times in (1, 16)}
    assert got == {1: (0, 3), 16: (3, 0)}, got


CASES = [a_copy_its_load_does_in_fewer_cycles_becomes_that_load,
         a_copy_the_unit_moves_in_fewer_cycles_stays_a_move,
         a_faster_unit_keeps_the_moves_its_machine_folds_into_the_load]


def main():
    from mlir.ir import Context, Location
    bad = 0
    for case in CASES:
        ctx = Context()
        ctx.allow_unregistered_dialects = True
        with ctx, Location.unknown():
            try:
                case()
                print(f"ok    {case.__name__}")
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
