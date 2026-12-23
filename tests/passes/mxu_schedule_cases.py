"""schedule_unit_instructions keeps the matrix unit's issues and its pops each in the order the lowering gave them
and places the rest around them, a read of C ahead of a write it cannot alias; a block's accesses of one bank step
from one base.   python3 tests/passes/mxu_schedule_cases.py"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.pytorchsim_tpu import (
    MxuMatmulOp, MxuPopOp, MxuPrepOp, MxuPushOp)
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import schedule_unit_instructions as sched  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_dot  # noqa: E402
from pytorchsim_triton_compiler.support.passes import dump_name  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import trip_count  # noqa: E402


def _one_array(name):
    """The machine file `name` resolves to, copied into a directory of its own without tpu_mxu_units: one matrix
    array, the stream these cases pin (two arrays split a dot's pairs between them)."""
    import yaml
    src = _target.resolve(name)
    m = yaml.safe_load(open(src))
    m.get("coprocessor", {}).pop("tpu_mxu_units", None)
    out = os.path.join(tempfile.mkdtemp(prefix="one_array_"), os.path.basename(src))
    yaml.safe_dump(m, open(out, "w"))
    return out


MXU = _one_array("tpuv6e")
EPI = os.path.join(ROOT, "tests", "cases", "mechanism", "tile", "tile_gemm_epilogue_at_pop.py")
WIDE = os.path.join(ROOT, "tests", "cases", "mechanism", "tile", "tile_gemm_wide_tile_grid.py")
# bf16 M 32, K 2048: K pairs in a loop, each staging its panel of eight pushes (two registers a group)
FEW = os.path.join(ROOT, "tests", "cases", "mechanism", "tile", "tile_gemm_streamed_few_inputs.py")
LOWER_DUMP = f"{dump_name(lower_dot)}.mlir"
SCHED_DUMP = f"{dump_name(sched)}.mlir"
_LOWERED = {}
UNIT = (MxuPrepOp.OPERATION_NAME, MxuPushOp.OPERATION_NAME, MxuMatmulOp.OPERATION_NAME,
        MxuPopOp.OPERATION_NAME)


def _lowered(kernel):
    """(the lowering's dump, the schedule pass's or None, 3-target-specific.mlir) of `kernel` compiled to
    lower on the v6e, as text."""
    if kernel not in _LOWERED:
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"), kernel,
                            "--workdir", d, "--to", "target-specific"], check=True, capture_output=True,
                           env=dict(os.environ, PYTORCHSIM_COMPILE_TARGET=MXU,
                                    PYTORCHSIM_COMPILE_IGNORE_EXPECT_IR="1", PYTORCHSIM_COMPILE_DUMP_PASSES="1"))
            dumps = {n.split("-", 1)[1]: n for n in os.listdir(os.path.join(d, "passes/3-target-specific"))}
            got = [os.path.join(d, "passes/3-target-specific", dumps.get(LOWER_DUMP, LOWER_DUMP)),
                   os.path.join(d, "passes/3-target-specific", dumps.get(SCHED_DUMP, SCHED_DUMP)),
                   os.path.join(d, "3-target-specific.mlir")]
            _LOWERED[kernel] = tuple(open(p).read() if os.path.exists(p) else None for p in got)
    return _LOWERED[kernel]


def _parse(text):
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx:
        return ctx, ir.Module.parse(text)


def _value(attr):
    return ir.BoolAttr(attr).value if isinstance(attr, ir.BoolAttr) else ir.IntegerAttr(attr).value


def _unit(o):
    """Unit op `o` as (name, (attribute, value) of each of its attributes by name)."""
    named = [o.attributes[i] for i in range(len(o.attributes))]
    return (o.name,) + tuple(sorted((a.name, _value(a.attr)) for a in named))


def _stream(op, out):
    """The unit ops under `op` in the order they run, as _unit gives them: a loop of constant trips
    its body that many times, an op of one region that region once, of two or more none."""
    for region in op.regions:
        for block in region.blocks:
            for o in [x.operation for x in block.operations]:
                if o.name in UNIT:
                    out.append(_unit(o))
                elif o.name in ("affine.for", "scf.for"):
                    trips = trip_count(o)
                    assert trips is not None, f"a loop of unknown trips drives the unit: {o.name}"
                    for _ in range(trips):
                        _stream(o, out)
                elif len(o.regions) == 1:
                    _stream(o, out)
                else:
                    assert not any(x.name in UNIT for x in _all(o)), o.name
    return out


def _all(op):
    out = []
    for region in op.regions:
        for block in region.blocks:
            for o in [x.operation for x in block.operations]:
                out.append(o)
                out.extend(_all(o))
    return out


def the_units_issues_and_pops_each_keep_the_lowerings_order():
    """Every unit op in the order the program issues it, loops expanded: the issues the same sequence before and
    after the pass, and the pops (bf16 with an epilogue, f32 wider than the lag), so the lowering's bound holds."""
    pop = lambda u: u[0] == MxuPopOp.OPERATION_NAME
    for kernel in (EPI, WIDE):
        before, after, _ = _lowered(kernel)
        assert after is not None, f"no {SCHED_DUMP}: the compile did not run the pass"
        ctx_a, m_a = _parse(before)
        with ctx_a:
            want = _stream(m_a.operation, [])
        ctx_b, m_b = _parse(after)
        with ctx_b:
            got = _stream(m_b.operation, [])
        assert want and [u for u in got if not pop(u)] == [u for u in want if not pop(u)], (kernel, len(want))
        assert [u for u in got if pop(u)] == [u for u in want if pop(u)], (kernel, len(want))


def a_panel_reads_its_weights_from_one_base_a_bank():
    """bf16, K = 2048 in a loop of K pairs: in a block, a weight register is read at an earlier
    one's offset plus a constant, so a block's weight reads -- a panel staged whole, or what a loop
    body stages of the next panel -- have one base, not an offset each (a panel at constant offsets
    is llc's to fold)."""
    _, after, _ = _lowered(FEW)
    assert after is not None, f"no {SCHED_DUMP}: the compile did not run the pass"
    ctx, m = _parse(after)
    with ctx:
        reads = bases = blocks = 0
        for o in _all(m.operation):
            for region in o.regions:
                for block in region.blocks:
                    seen = set()
                    before = reads
                    for x in [y.operation for y in block.operations]:
                        prep = x.name == MxuPrepOp.OPERATION_NAME
                        if not (prep or x.name == MxuPushOp.OPERATION_NAME) or (
                                prep and ir.BoolAttr(x.attributes["input"]).value):
                            continue
                        read = x.operands[0].owner
                        if getattr(read, "name", None) != "vector.transfer_read":
                            continue
                        at = read.operands[2]
                        reads += 1
                        if not sched._linear(at, {})[0]:
                            continue
                        steps = getattr(at.owner, "name", None) == "arith.addi" and any(
                            v in seen for v in at.owner.operands)
                        bases += at not in seen and not steps
                        seen.add(at)
                    blocks += reads > before
        assert reads and bases <= blocks, f"{bases} bases for {reads} weight reads in {blocks} blocks"


def _one_block(src):
    """`src` parsed, the pass run over it, and its func's ops as names with the vector offsets
    they access (the transfer's last index, a constant)."""
    ctx, m = _parse(src)
    with ctx, ir.Location.unknown():
        sched.schedule(m, _target.load(MXU))
        assert m.operation.verify()
        body = [x.operation for x in m.body.operations[0].regions[0].blocks[0].operations]
        out = []
        for o in body:
            if o.name in ("vector.transfer_read", "vector.transfer_write"):
                at = o.operands[-1 if o.name == "vector.transfer_write" else 2]
                out.append((o.name.split(".")[1], ir.IntegerAttr(at.owner.attributes["value"]).value))
            elif o.name == MxuPopOp.OPERATION_NAME:
                out.append(("pop", None))
        return out


_TWO_POPS = """
func.func @f(%c: memref<1x64xf32>, %w: vector<8xi32>) {
  %z = arith.constant 0 : index
  %a = arith.constant 0 : index
  %b = arith.constant OFFSET : index
  %pad = arith.constant 0.0 : f32
  %rvl = arith.constant 8 : i64
  "pytorchsim_tpu.mxu.prep"(%w, %rvl) {format = 0 : i64, input = false} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.push"(%w, %rvl) {format = 0 : i64, second_half = false} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.prep"(%w, %rvl) {format = 0 : i64, input = true} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.matmul"(%w, %rvl) {format = 0 : i64, latch = true} : (vector<8xi32>, i64) -> ()
  %p0 = "pytorchsim_tpu.mxu.pop"(%rvl) {format = 0 : i64, upper = false} : (i64) -> vector<8xi32>
  %f0 = arith.bitcast %p0 : vector<8xi32> to vector<8xf32>
  %r0 = vector.transfer_read %c[%z, %a], %pad {in_bounds = [true]} : memref<1x64xf32>, vector<8xf32>
  %s0 = arith.addf %r0, %f0 : vector<8xf32>
  vector.transfer_write %s0, %c[%z, %a] {in_bounds = [true]} : vector<8xf32>, memref<1x64xf32>
  %p1 = "pytorchsim_tpu.mxu.pop"(%rvl) {format = 0 : i64, upper = true} : (i64) -> vector<8xi32>
  %f1 = arith.bitcast %p1 : vector<8xi32> to vector<8xf32>
  %r1 = vector.transfer_read %c[%z, %b], %pad {in_bounds = [true]} : memref<1x64xf32>, vector<8xf32>
  %s1 = arith.addf %r1, %f1 : vector<8xf32>
  vector.transfer_write %s1, %c[%z, %b] {in_bounds = [true]} : vector<8xf32>, memref<1x64xf32>
  return
}
"""


def a_read_of_c_moves_ahead_of_a_write_it_cannot_alias():
    """Two pops into C at offsets 0 and 8, eight f32 each: the second read ahead of the first write, both reads
    ahead of the second pop."""
    got = _one_block(_TWO_POPS.replace("OFFSET", "8"))
    pops = [k for k, g in enumerate(got) if g[0] == "pop"]
    assert got.index(("transfer_read", 8)) < got.index(("transfer_write", 0)), got
    assert max(got.index(("transfer_read", 0)), got.index(("transfer_read", 8))) < pops[1], got


def a_read_of_c_stays_behind_a_write_that_overlaps_it():
    """At offsets 0 and 4 the second read sees the first write's last four elements: it stays
    after that write, whatever the grouping would rather."""
    got = _one_block(_TWO_POPS.replace("OFFSET", "4"))
    assert got.index(("transfer_write", 0)) < got.index(("transfer_read", 4)), got


_TWO_MASKS = """
func.func @f(%c: memref<1x64xf32>, %w: vector<8xi32>) {
  %z = arith.constant 0 : index
  %a = arith.constant 0 : index
  %b = arith.constant 8 : index
  %pad = arith.constant 0.0 : f32
  %rvl = arith.constant 8 : i64
  %row = arith.constant dense<3> : vector<8xi32>
  %no = arith.constant dense<-1.0e30> : vector<8xf32>
  "pytorchsim_tpu.mxu.prep"(%w, %rvl) {format = 0 : i64, input = false} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.push"(%w, %rvl) {format = 0 : i64, second_half = false} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.prep"(%w, %rvl) {format = 0 : i64, input = true} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.matmul"(%w, %rvl) {format = 0 : i64, latch = true} : (vector<8xi32>, i64) -> ()
  %p0 = "pytorchsim_tpu.mxu.pop"(%rvl) {format = 0 : i64, upper = false} : (i64) -> vector<8xi32>
  %f0 = arith.bitcast %p0 : vector<8xi32> to vector<8xf32>
  %l0 = "pytorchsim.lane_id"() <{lanes = 128 : i64}> : () -> vector<8xindex>
  %i0 = arith.index_cast %l0 : vector<8xindex> to vector<8xi32>
  %k0 = arith.cmpi sge, %row, %i0 : vector<8xi32>
  %s0 = arith.select %k0, %f0, %no : vector<8xi1>, vector<8xf32>
  vector.transfer_write %s0, %c[%z, %a] {in_bounds = [true]} : vector<8xf32>, memref<1x64xf32>
  %p1 = "pytorchsim_tpu.mxu.pop"(%rvl) {format = 0 : i64, upper = true} : (i64) -> vector<8xi32>
  %f1 = arith.bitcast %p1 : vector<8xi32> to vector<8xf32>
  %l1 = "pytorchsim.lane_id"() <{lanes = 128 : i64}> : () -> vector<8xindex>
  %i1 = arith.index_cast %l1 : vector<8xindex> to vector<8xi32>
  %k1 = arith.cmpi sge, %row, %i1 : vector<8xi32>
  %s1 = arith.select %k1, %f1, %no : vector<8xi1>, vector<8xf32>
  vector.transfer_write %s1, %c[%z, %b] {in_bounds = [true]} : vector<8xf32>, memref<1x64xf32>
  return
}
"""


def each_pops_lane_number_stays_its_own():
    """Two pops, each masked by a lane number of its own (the query blocks of an unrolled causal
    loop): the lane numbers are not merged into one, which with all a mask makes of it would live
    from the first pop that reads it to the last."""
    ctx, m = _parse(_TWO_MASKS)
    with ctx, ir.Location.unknown():
        sched.schedule(m, _target.load(MXU))
        assert m.operation.verify()
        body = list(m.body.operations[0].regions[0].blocks[0].operations)
        lane_ids = [x for x in body if isinstance(x.operation.opview, pytorchsim.LaneIdOp)]
        assert len(lane_ids) == 2, body


_TWO_DOTS = """
func.func @f(%c: memref<2x8xf32>, %w: vector<8xi32>, %v: vector<8xi32>, %x: vector<8xi32>) {
  %z = arith.constant 0 : index
  %one = arith.constant 1 : index
  %rvl = arith.constant 8 : i64
  "pytorchsim_tpu.mxu.push"(%w, %rvl) {format = 0 : i64, second_half = false} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.prep"(%x, %rvl) {format = 0 : i64, input = true} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.matmul"(%x, %rvl) {format = 0 : i64, latch = true} : (vector<8xi32>, i64) -> ()
  %p0 = "pytorchsim_tpu.mxu.pop"(%rvl) {format = 0 : i64, upper = false} : (i64) -> vector<8xi32>
  %f0 = arith.bitcast %p0 : vector<8xi32> to vector<8xf32>
  vector.transfer_write %f0, %c[%z, %z] {in_bounds = [true]} : vector<8xf32>, memref<2x8xf32>
  "pytorchsim_tpu.mxu.push"(%v, %rvl) {format = 0 : i64, second_half = false} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.prep"(%x, %rvl) {format = 0 : i64, input = true} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.matmul"(%x, %rvl) {format = 0 : i64, latch = true} : (vector<8xi32>, i64) -> ()
  %p1 = "pytorchsim_tpu.mxu.pop"(%rvl) {format = 0 : i64, upper = false} : (i64) -> vector<8xi32>
  %f1 = arith.bitcast %p1 : vector<8xi32> to vector<8xf32>
  vector.transfer_write %f1, %c[%one, %z] {in_bounds = [true]} : vector<8xf32>, memref<2x8xf32>
  return
}
"""


def a_matmul_pushes_its_weights_ahead_of_the_pops_of_the_one_before():
    """Two matmuls of their own weights, each popped once: the second's push and matmul go ahead of the first's
    pop, which waits out the unit's delay; the pops keep their order."""
    ctx, m = _parse(_TWO_DOTS)
    with ctx, ir.Location.unknown():
        sched.schedule(m, _target.load(MXU))
        assert m.operation.verify()
        body = [x.operation.name for x in m.body.operations[0].regions[0].blocks[0].operations]
        unit = [n.rsplit(".", 1)[-1] for n in body if n.startswith("pytorchsim_tpu.mxu.")]
        assert unit == ["push", "prep", "matmul", "push", "prep", "matmul", "pop", "pop"], unit


CASES = [the_units_issues_and_pops_each_keep_the_lowerings_order,
         a_matmul_pushes_its_weights_ahead_of_the_pops_of_the_one_before,
         a_panel_reads_its_weights_from_one_base_a_bank,
         a_read_of_c_moves_ahead_of_a_write_it_cannot_alias,
         a_read_of_c_stays_behind_a_write_that_overlaps_it,
         each_pops_lane_number_stays_its_own]

if __name__ == "__main__":
    failed = 0
    for case in CASES:
        try:
            case()
            print("PASS ", case.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL ", case.__name__, "--", e)
    sys.exit(1 if failed else 0)
