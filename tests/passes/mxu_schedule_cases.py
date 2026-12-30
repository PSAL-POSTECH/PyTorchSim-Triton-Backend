"""schedule_unit_instructions keeps the matrix unit's issues and its pops each in the order the lowering gave them
and places the rest around them, a read of C ahead of a write it cannot alias; a loop's invariants are hoisted.
    python3 tests/passes/mxu_schedule_cases.py"""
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


# One matmul of eight f32 rows whose weights hold both halves of the columns: a pop of each half.
_ISSUE = """
  %rvl = arith.constant 8 : i64
  "pytorchsim_tpu.mxu.prep"(%w, %rvl) {format = 0 : i64, input = false} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.push"(%w, %rvl) {format = 0 : i64, second_half = false} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.prep"(%w, %rvl) {format = 0 : i64, input = true} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.matmul"(%w, %rvl) {format = 0 : i64, latch = true} : (vector<8xi32>, i64) -> ()"""

_TWO_POPS = """
func.func @f(%c: memref<1x64xf32>, %w: vector<8xi32>) {
  %z = arith.constant 0 : index
  %a = arith.constant 0 : index
  %b = arith.constant OFFSET : index
  %pad = arith.constant 0.0 : f32""" + _ISSUE + """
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
  %pad = arith.constant 0.0 : f32""" + _ISSUE + """
  %row = arith.constant dense<3> : vector<8xi32>
  %no = arith.constant dense<-1.0e30> : vector<8xf32>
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


def _matmul(w):
    """A matmul of eight f32 rows on weights `w`."""
    return f"""
  "pytorchsim_tpu.mxu.push"({w}, %rvl) {{format = 0 : i64, second_half = false}} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.prep"(%x, %rvl) {{format = 0 : i64, input = true}} : (vector<8xi32>, i64) -> ()
  "pytorchsim_tpu.mxu.matmul"(%x, %rvl) {{format = 0 : i64, latch = true}} : (vector<8xi32>, i64) -> ()"""


def _pop(k):
    """The pop of a matmul's rows into row `k` of %c."""
    return f"""
  %p{k} = "pytorchsim_tpu.mxu.pop"(%rvl) {{format = 0 : i64, upper = false}} : (i64) -> vector<8xi32>
  %f{k} = arith.bitcast %p{k} : vector<8xi32> to vector<8xf32>
  vector.transfer_write %f{k}, %c[%c{k}, %c0] {{in_bounds = [true]}} : vector<8xf32>, memref<4x8xf32>"""


def _loop(trips, *body):
    """A loop the kernel wrote, of `trips` trips: a constant of _scheduled, or %n."""
    return f"""
  scf.for %t = %c0 to {trips} step %c1 {{{"".join(body)}
  }}"""


def _names(block):
    """The matrix unit's ops and the waits of `block` in order by their short names, a loop as the list of its own."""
    ops = [x.operation for x in block.operations]
    return [_names(o.regions[0].blocks[0]) if len(o.regions) else o.name.rsplit(".", 1)[-1]
            for o in ops if len(o.regions) or o.name in (*UNIT, pytorchsim.WaitOp.OPERATION_NAME)]


def _scheduled(*parts):
    """_names of a function of `parts`, scheduled; %n is a value of the run."""
    constants = "".join(f"  %c{k} = arith.constant {k} : index\n" for k in (0, 1, 2, 3, 4, 10 ** 9))
    ctx, m = _parse(f"""
func.func @f(%c: memref<4x8xf32>, %w: vector<8xi32>, %v: vector<8xi32>, %x: vector<8xi32>, %e: vector<64xf32>,
             %n: index) {{
{constants}  %zero = arith.constant 0 : i32
  %rvl = arith.constant 8 : i64{"".join(parts)}
  return
}}
""")
    with ctx, ir.Location.unknown():
        sched.schedule(m, _target.load(MXU))
        assert m.operation.verify()
        return _names(m.body.operations[0].regions[0].blocks[0])


_DOTS = (_matmul("%w"), _pop(0), _matmul("%v"), _pop(1))
_PAIRED = ["push", "prep", "matmul", "push", "prep", "matmul", "pop", "pop"]


def matmuls_beside_a_loop_of_constant_trips_are_ordered_as_without_it():
    """Two matmuls in front of a loop the kernel wrote, its trips a constant: the second's push goes ahead of the
    first's pop, as where no loop is. With trips the run gives too: a trip leaves the unit as it found it."""
    assert _scheduled(*_DOTS) == _PAIRED
    dot = ["push", "prep", "matmul", "pop"]
    for trips in ("%c2", "%n"):
        got = _scheduled(*_DOTS, _loop(trips, _matmul("%w"), _pop(2)))
        assert got == [*_PAIRED, dot], (trips, got)


def what_each_trip_pushes_is_popped_behind_the_loop():
    """A matmul in each of three trips and their three pops behind the loop: taken for one trip, it leaves nothing
    for the second pop, and the program is refused."""
    got = _scheduled(_loop("%c3", _matmul("%w")), _pop(0), _pop(1), _pop(2))
    assert got == [["push", "prep", "matmul"], "pop", "pop", "pop"], got


def a_block_is_ordered_from_what_all_trips_before_it_left():
    """Four pushes into the exp unit, a loop of four trips that pops them, and a loop of two matmuls and an exp,
    which the unit refuses while it holds more than two of the pushes: it holds none, and the matmuls are ordered."""
    push = '\n  "pytorchsim_tpu.eup.push"(%e) : (vector<64xf32>) -> ()'
    pop = '\n  %y = "pytorchsim_tpu.eup.pop"() : () -> vector<64xf32>'
    exp = '\n  %y = "pytorchsim_tpu.sfu.exp"(%e) : (vector<64xf32>) -> vector<64xf32>'
    got = _scheduled(push * 4, _loop("%c4", pop), _loop("%c2", *_DOTS, exp))
    assert got == [[], _PAIRED], got


def _loaded(*names, **places):
    """The weights %w`name` of each of `names`: their loads one after the other, from %c0 or the place `places` gives
    for the name, then their waits."""
    n = 65536
    dram, tile = f"memref<{n}xi32>", f"memref<{n}xi32, 1>"
    loads = [f"""
  %t{x} = memref.alloc() : {tile}
  %d{x} = memref.alloc() : {dram}
  "pytorchsim.transfer"(%d{x}, {places.get(x, "%c0")}, %t{x}, %c0, %c{k})
      <{{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [1],
        operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}}>
      : ({dram}, index, {tile}, index, index) -> ()""" for k, x in enumerate(names)]
    waits = [f"""
  %n{x} = arith.constant {n} : index
  "pytorchsim.wait"(%c{k}, %n{x}, %t{x}, %d{x}) : (index, index, {tile}, {dram}) -> ()
  %w{x} = vector.transfer_read %t{x}[%c0], %zero {{in_bounds = [true]}} : {tile}, vector<8xi32>"""
             for k, x in enumerate(names)]
    return "".join(loads + waits)


def the_first_weights_are_used_while_the_next_are_loaded():
    """Two weights loaded where the function starts, a matmul on each: the engine brings one behind the other. Taken to
    come together, both are waited for before the first matmul; and so they are where the one used first is written last
    and starts first, the other's place being computed, if the queue is the program's. In a loop, whose trip before may
    have left the engine busy, and behind one, a load still counts alone."""
    both = _matmul("%wa") + _pop(0) + _matmul("%wb") + _pop(1)
    dots, dot = _loaded("a", "b") + both, ["push", "prep", "matmul", "pop"]
    assert _scheduled(dots) == ["wait", *dot, "wait", *dot], _scheduled(dots)
    got = _scheduled("\n  %at = arith.muli %n, %n : index", _loaded("b", "a", b="%at"), both)
    assert got == ["wait", *dot, "wait", *dot], got
    assert _scheduled(_loop("%c2", dots)) == [["wait", "wait", *_PAIRED]], _scheduled(_loop("%c2", dots))
    got = _scheduled(_loop("%c2", _matmul("%w"), _pop(2)), dots)
    assert got[1:] == ["wait", "wait", *_PAIRED], got


def a_loop_is_walked_until_its_trips_repeat():
    """A billion trips, each of which leaves the unit as it found it: the walk ends with the first that does."""
    got = _scheduled(*_DOTS, _loop("%c1000000000", _matmul("%w"), _pop(2)))
    assert got == [*_PAIRED, ["push", "prep", "matmul", "pop"]], got


_NESTED_READS = """
func.func @f(%c: memref<64xf32, 1>) {
  %x = memref.alloc() : memref<2xf32, 1>
  %one = arith.constant dense<1.0> : vector<2xf32>
  %zero = arith.constant 0 : index
  affine.vector_store %one, %x[%zero] : memref<2xf32, 1>, vector<2xf32>
  %vl = arith.constant 8 : i64
  %lane = "pytorchsim_tpu.misc.lane_idx"(%vl) : (i64) -> vector<8xi32>
  affine.for %r = 0 to 64 step 8 {
    affine.for %k = 0 to 2 {
      %e = affine.vector_load %x[%k] : memref<2xf32, 1>, vector<1xf32>
      %s = vector.shuffle %e, %e [0, 0, 0, 0, 0, 0, 0, 0] : vector<1xf32>, vector<1xf32>
      %a = affine.vector_load %c[%r] : memref<64xf32, 1>, vector<8xf32>
      %b = arith.addf %a, %s : vector<8xf32>
      affine.vector_store %b, %c[%r] : memref<64xf32, 1>, vector<8xf32>
    }
  }
  return
}
"""


def a_nested_loops_read_is_made_once_for_the_loop_around_it():
    """No matrix unit, two values read and splatted in a loop inside the rows': unrolled, each is read and
    splatted once, not once a row block."""
    ctx, m = _parse(_NESTED_READS)
    with ctx, ir.Location.unknown():
        sched.schedule(m, _target.load(MXU))
        assert m.operation.verify()
        body = [x.operation for x in m.body.operations[0].regions[0].blocks[0].operations]
        names = [o.name for o in body]
        assert "affine.for" not in names, names
        reads = [o for o in body if o.name == "affine.vector_load" and str(o.results[0].type) == "vector<1xf32>"]
        assert (len(reads), names.count("vector.shuffle"), names.count("arith.addf")) == (2, 2, 16), names


CASES = [the_units_issues_and_pops_each_keep_the_lowerings_order,
         a_matmul_pushes_its_weights_ahead_of_the_pops_of_the_one_before,
         matmuls_beside_a_loop_of_constant_trips_are_ordered_as_without_it,
         what_each_trip_pushes_is_popped_behind_the_loop,
         a_block_is_ordered_from_what_all_trips_before_it_left,
         a_loop_is_walked_until_its_trips_repeat,
         the_first_weights_are_used_while_the_next_are_loaded,
         a_read_of_c_moves_ahead_of_a_write_it_cannot_alias,
         a_read_of_c_stays_behind_a_write_that_overlaps_it,
         each_pops_lane_number_stays_its_own,
         a_nested_loops_read_is_made_once_for_the_loop_around_it]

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
