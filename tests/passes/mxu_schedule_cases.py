"""schedule_mxu_stream issues the matrix unit's stream as the lowering gave it, a matmul's pushes ahead of the one
before's pops where the lowering's order is kept for each, and places the rest around it: a steady loop reads C
ahead of an input's pops and adds each pop's result after the next pop; a block's accesses of one bank step from one
base; two heads' matrix and cross-lane work interleave, a loop of one matmul's pushes moved as that matmul; two folds
take one tile, no push between the pops of a result; an exp is pushed ahead of the pop before, and of a store's DMA
between them; in the lowering's order the stream is the lowering's.
python3 tests/passes/mxu_schedule_cases.py"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler import toolchain  # noqa: E402
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.targets.tpu.pytorchsim_tpu import MxuMatmulOp, MxuPopOp, MxuPrepOp, MxuPushOp
from pytorchsim_triton_compiler.targets.tpu import schedule_mxu_stream as sched  # noqa: E402
from pytorchsim_triton_compiler.targets.tpu import convert_pytorchsim_to_pytorchsim_tpu  # noqa: E402
from pytorchsim_triton_compiler.passes import pass_name  # noqa: E402
from pytorchsim_triton_compiler.passes.utils.ir_utils import trip_count  # noqa: E402
from pytorchsim_triton_compiler.driver.stage import INTERLEAVED, LOWERING  # noqa: E402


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
LOWER_DUMP = f"01-{pass_name(convert_pytorchsim_to_pytorchsim_tpu)}.mlir"
SCHED_DUMP = f"02-{pass_name(sched)}.mlir"
_LOWERED = {}
UNIT = (MxuPrepOp.OPERATION_NAME, MxuPushOp.OPERATION_NAME, MxuMatmulOp.OPERATION_NAME,
        MxuPopOp.OPERATION_NAME)


def _lowered(kernel):
    """(the lowering's dump, the schedule pass's or None, 09-custom.mlir) of `kernel` compiled to
    lower on the v6e, as text."""
    if kernel not in _LOWERED:
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"), kernel,
                            "--workdir", d, "--to", "lower"], check=True, capture_output=True,
                           env=dict(os.environ, PYTORCHSIM_COMPILE_TARGET=MXU,
                                    PYTORCHSIM_COMPILE_IGNORE_EXPECT_IR="1"))
            got = [os.path.join(d, "09-passes", LOWER_DUMP), os.path.join(d, "09-passes", SCHED_DUMP),
                   os.path.join(d, "09-custom.mlir")]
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


TWO_HEADS = os.path.join(ROOT, "tests", "cases", "mechanism", "ops", "ops_two_heads_decode_overlap.py")


def _units_in_order(text):
    """(stream, name, attributes) of every pytorchsim_tpu unit op of a dump, in program order: the stream its
    unit's, the matrix unit's pushes and pops apart."""
    ctx, m = _parse(text)
    with ctx:
        out = []
        for o in _all(m.operation):
            parts = o.name.split(".")
            if parts[0] == "pytorchsim_tpu" and len(parts) > 2 and parts[1] in sched.UNITS:
                named = [o.attributes[i] for i in range(len(o.attributes))]
                stream = parts[1] + (".pop" if parts[1] == "mxu" and parts[2] == "pop" else "")
                out.append((stream, o.name) + tuple(sorted((a.name, str(a.attr)) for a in named)))
        return out


def _queues(seq):
    """The ops of each queue a stream of _units_in_order feeds, in order: the MXU's issues and its pops, the EUP's
    pushes and its pops, and each XLU's pushes and its pops (a push may go ahead of a pop before it)."""
    out = {}
    for s in seq:
        key = s[0]
        if s[0] in ("eup", "xlu"):
            key = (s[0], dict(s[2:]).get("unit", "0"), s[1].endswith(".pop"))
        out.setdefault(key, []).append(s)
    return {k: tuple(v) for k, v in out.items()}


def a_head_is_pushed_before_the_other_heads_scores_are_popped():
    """Two decode heads that share no tile: after the pass the second q @ k.T is pushed before the first one's
    scores are popped, and the first head's row max before the second one's are, where the lowering emitted each
    dot whole and the softmax after both; each unit's queues (_queues) are the lowering's."""
    before, after, _ = _lowered(TWO_HEADS)
    assert after is not None, f"no {SCHED_DUMP}: the compile did not run the pass"
    was, now = _units_in_order(before), _units_in_order(after)
    a, b = _queues(was), _queues(now)
    assert a == b, [k for k in set(a) | set(b) if a.get(k) != b.get(k)]

    def at(seq, stream):
        return [i for i, s in enumerate(seq) if s[0] == stream]

    pops, issues = at(was, "mxu.pop"), at(was, "mxu")
    first_run = next(k for k in range(1, len(pops) + 1) if k == len(pops) or pops[k] != pops[k - 1] + 1)
    second_run = next(k for k in range(first_run + 1, len(pops) + 1)
                      if k == len(pops) or pops[k] != pops[k - 1] + 1)
    push_b = sum(1 for i in issues if i < pops[0])
    xlu_push = next(i for i, s in enumerate(was) if s[0] == "xlu" and not s[1].endswith(".pop"))
    assert issues[push_b] > pops[0] and xlu_push > pops[second_run - 1], \
        "the lowering already interleaves the heads: the case pins nothing"
    pops, issues = at(now, "mxu.pop"), at(now, "mxu")
    xlu_push = next(i for i, s in enumerate(now) if s[0] == "xlu" and not s[1].endswith(".pop"))
    assert issues[push_b] < pops[0], (issues[push_b], pops[0])
    assert xlu_push < pops[second_run - 1], (xlu_push, pops[second_run - 1])


def the_lowerings_order_keeps_the_stream_the_lowering_emitted():
    """The two heads in the lowering's order keep the stream the lowering emitted, and no block is reported
    moved; in the interleaved order the stream moves and its block is reported."""
    before, _, _ = _lowered(TWO_HEADS)
    was, got = _units_in_order(before), {}
    for order in (LOWERING, INTERLEAVED):
        ctx, m = _parse(before)
        moved = set()
        with ctx, ir.Location.unknown():
            sched.run(m, mxu_order=order, mxu_moved=moved)
            got[order] = (_units_in_order(str(m)), moved)
    assert got[LOWERING] == (was, set()), got[LOWERING][1]
    assert got[INTERLEAVED][0] != was and got[INTERLEAVED][1], got[INTERLEAVED][1]


LOOP_HEADS = os.path.join(ROOT, "tests", "cases", "mechanism", "ops", "ops_two_heads_decode_pushes_in_a_loop.py")


def a_head_pushed_in_a_loop_goes_before_the_other_heads_pops():
    """Two decode heads whose q @ k.T push their weights in a loop: after the pass head B's q @ k.T, loop and all,
    is issued before head A's scores are popped, where the lowering held it behind them; each queue is the
    lowering's."""
    before, after, _ = _lowered(LOOP_HEADS)
    assert after is not None, f"no {SCHED_DUMP}: the compile did not run the pass"
    ctx, m = _parse(before)
    with ctx:
        loops = [o for o in _all(m.operation) if o.name in ("affine.for", "scf.for")
                 and any(x.name == MxuPushOp.OPERATION_NAME for x in _all(o))
                 and not any(x.name == MxuPopOp.OPERATION_NAME for x in _all(o))]
    assert loops, "no loop of pushes: the case pins nothing"
    was, now = _units_in_order(before), _units_in_order(after)
    a, b = _queues(was), _queues(now)
    assert a == b, [k for k in set(a) | set(b) if a.get(k) != b.get(k)]

    def ahead(seq):
        first_pop = next(i for i, s in enumerate(seq) if s[0] == "mxu.pop")
        return sum(1 for s in seq[:first_pop] if s[0] == "mxu")

    assert ahead(now) == 2 * ahead(was), (ahead(was), ahead(now))


TWO_FOLDS = os.path.join(ROOT, "tests", "cases", "mechanism", "reduce", "reduce_two_folds_one_tile.py")


def two_folds_are_pushed_ahead_of_their_pops():
    """Two row sums that share nothing: the lowering pushes and pops each in turn (on xlu0 and xlu1, the v6e's two),
    after the pass both pushes go before both pops (one wait)."""
    before, after, _ = _lowered(TWO_FOLDS)
    assert after is not None, f"no {SCHED_DUMP}: the compile did not run the pass"

    def xlu(text):
        return [s[1].split(".")[-1] for s in _units_in_order(text) if s[0] == "xlu"]

    assert xlu(before) == ["push_reduce", "pop", "push_reduce", "pop"], xlu(before)
    assert xlu(after) == ["push_reduce", "push_reduce", "pop", "pop"], xlu(after)


TWO_ROWS = os.path.join(ROOT, "tests", "cases", "mechanism", "reduce", "reduce_two_softmax_rows.py")


def a_closed_fold_lets_the_next_on_its_xlu_go_ahead():
    """Two softmax rows that share nothing, a max then a sum each: the lowering puts the reduces on xlu0 and xlu1 in
    turn, every push closing its tile, and pushes and pops each in turn; after the pass the second max is pushed ahead
    of the first max's pop, with the first row's exp and sum between them in the lowering."""
    before, after, _ = _lowered(TWO_ROWS)
    assert after is not None, f"no {SCHED_DUMP}: the compile did not run the pass"

    def xlu(text):
        out = []
        for s in _units_in_order(text):
            if s[0] == "xlu":
                named = dict(s[2:])
                out.append((s[1].split(".")[-1], named.get("unit", "0").split(" ")[0], "last" in named))
        return out

    push, pop = "push_reduce", "pop"
    assert xlu(before) == [(push, "0", True), (pop, "0", False), (push, "1", True), (pop, "1", False)] * 2, \
        xlu(before)
    on0 = [k for k, _, _ in (x for x in xlu(after) if x[1] == "0")]
    assert on0 == [push, push, pop, pop], xlu(after)


def no_push_comes_between_the_pops_of_a_result():
    """A fold of 128 rows popped in two turns, the next fold on its XLU pushing what the first turn gave: ready
    between the pops, the push still waits for the second, or the unit drops the rows it has left."""
    push = '"pytorchsim_tpu.xlu.push_reduce"(%{}, %n) <{{kind = "{}"{}}}> : (vector<64xi32>, i64) -> ()'
    pop = '%{} = "pytorchsim_tpu.xlu.pop"(%n) <{{mode = "reduce"}}> : (i64) -> vector<64xi32>'
    write = 'vector.transfer_write %{}, %m[%{}] {{in_bounds = [true]}} : vector<64xi32>, memref<256xi32, 1>'
    body = [push.format("v", "max", ""), push.format("v", "max", ", last"), pop.format("a"), pop.format("b"),
            push.format("a", "sum", ", last"), pop.format("c"),
            write.format("b", "c0"), write.format("c", "c64")]
    ctx, m = _parse("""func.func @f(%v: vector<64xi32>, %m: memref<256xi32, 1>) {
      %n = arith.constant 64 : i64
      %c0 = arith.constant 0 : index
      %c64 = arith.constant 64 : index
      """ + "\n      ".join(body) + "\n      return\n    }")
    with ctx, ir.Location.unknown():
        sched.run(m)
        got = [o.name.split(".")[-1] for o in _all(m.operation) if ".xlu." in o.name]
    assert got == ["push_reduce", "push_reduce", "pop", "pop", "push_reduce", "pop"], got


TWO_EXPS = os.path.join(ROOT, "tests", "cases", "mechanism", "ops", "ops_two_exps_one_queue.py")


def an_exp_is_pushed_ahead_of_the_pop_before():
    """Two exps that share nothing, each in a loop of one trip: the lowering pushes and pops each in turn, after the
    pass the loops are gone and both pushes go before both pops (the EUP's latency waited once)."""
    before, after, _ = _lowered(TWO_EXPS)
    assert after is not None, f"no {SCHED_DUMP}: the compile did not run the pass"

    def eup(text):
        return [s[1].split(".")[-1] for s in _units_in_order(text) if s[0] == "eup"]

    assert eup(before) == ["push", "pop", "push", "pop"], eup(before)
    assert eup(after) == ["push", "push", "pop", "pop"], eup(after)
    ctx, m = _parse(after)
    with ctx:
        assert not [o for o in _all(m.operation) if o.name == "affine.for" and trip_count(o) == 1
                    and any(x.name.startswith("pytorchsim_tpu.eup.") for x in _all(o))]


PACKED_EXPS = os.path.join(ROOT, "tests", "cases", "mechanism", "ops", "ops_two_exps_packed_stores.py")


def an_exp_is_pushed_ahead_of_a_store_between():
    """Two exps each in a loop of one trip that also packs its result, a store DMA after each: the lowering pushes
    and pops each in turn, after the pass both pushes go before both pops and no such loop is left."""
    before, after, _ = _lowered(PACKED_EXPS)
    assert after is not None, f"no {SCHED_DUMP}: the compile did not run the pass"

    def eup(text):
        return [s[1].split(".")[-1] for s in _units_in_order(text) if s[0] == "eup"]

    assert eup(before) == ["push", "pop", "push", "pop"], eup(before)
    assert eup(after) == ["push", "push", "pop", "pop"], eup(after)
    ctx, m = _parse(after)
    with ctx:
        assert not [o for o in _all(m.operation) if o.name == "affine.for" and trip_count(o) == 1
                    and any(x.name.startswith("pytorchsim_tpu.eup.") for x in _all(o))]


def _steady_bodies(module):
    """The block of every innermost loop that both pushes and pops."""
    out = []
    for o in _all(module.operation):
        if o.name != "affine.for":
            continue
        body = [x.operation for x in o.regions[0].blocks[0].operations]
        if any(x.regions for x in body):
            continue
        units = [x for x in body if x.name in UNIT]
        if any(len(x.results) for x in units) and any(not len(x.results) for x in units):
            out.append(body)
    return out


def _runs(body):
    """Each run of pops of `body`, from its first pop up to the next push, as (its pops, the other
    ops among and after them)."""
    out, i = [], 0
    while i < len(body):
        if body[i].name in UNIT and len(body[i].results):
            k = i
            while k < len(body) and not (body[k].name in UNIT and not len(body[k].results)):
                k += 1
            span = body[i:k]
            out.append(([o for o in span if o.name in UNIT], [o for o in span if o.name not in UNIT]))
            i = k
        else:
            i += 1
    return out


def _pop_of(add):
    """The pop whose result `add` takes, through the bitcast that makes it a float, or None."""
    for v in add.operands:
        o = v.owner
        if getattr(o, "name", None) == "arith.bitcast":
            o = o.operands[0].owner
        if getattr(o, "name", None) == MxuPopOp.OPERATION_NAME:
            return o
    return None


def the_unit_runs_the_same_stream_the_lowering_emitted():
    """Every unit op in the order the program issues it, loops expanded: the same sequence before
    and after the pass (bf16 with an epilogue, f32 wider than the lag), so the lowering's bound holds."""
    for kernel in (EPI, WIDE):
        before, after, _ = _lowered(kernel)
        assert after is not None, f"no {SCHED_DUMP}: the compile did not run the pass"
        ctx_a, m_a = _parse(before)
        with ctx_a:
            want = _stream(m_a.operation, [])
        ctx_b, m_b = _parse(after)
        with ctx_b:
            got = _stream(m_b.operation, [])
        assert want and got == want, (kernel, len(want), len(got))


def a_steady_loop_reads_c_before_its_pops_and_adds_each_after_the_next_pop():
    """bf16 512^3 past the lag: before each run of pops of a steady loop every read of C its adds
    take, and each pop's add after the pop that follows it -- used while the next pop is under way."""
    _, after, _ = _lowered(EPI)
    ctx, m = _parse(after)
    with ctx:
        bodies = _steady_bodies(m)
        assert bodies, "no steady loop"
        checked = 0
        for body in bodies:
            at = {o: i for i, o in enumerate(body)}
            for pops, rest in _runs(body):
                assert len(pops) >= 2, f"a run of {len(pops)} pop: its C chain comes before the next pop"
                adds = [o for o in rest if o.name == "arith.addf"]
                if not adds:
                    continue
                checked += 1
                reads = [v.owner for a in adds for v in a.operands
                         if getattr(v.owner, "name", None) == "vector.transfer_read"]
                assert len(reads) == len(adds), "an add of C reads no C"
                assert all(at[r] < at[pops[0]] for r in reads), "a read of C after the pops"
                for a in adds:
                    pop = _pop_of(a)
                    assert pop in pops, "an add takes no pop of its run"
                    k = pops.index(pop)
                    if k + 1 < len(pops):
                        assert at[a] > at[pops[k + 1]], f"pop {k}'s add before pop {k + 1}"
                interleaved = [a for a in adds if at[a] < at[pops[-1]]]
                assert len(pops) < 3 or interleaved, "every add after the whole run"
        assert checked, "no steady loop adds into C"


def a_steady_loop_reads_each_input_ahead_of_the_pops_before_its_push():
    """bf16 512^3: a steady loop's body issues one vmatmul, and the A registers each pushes are
    read before the run of pops that precedes the push, so the read is under way while they pop."""
    _, after, _ = _lowered(EPI)
    ctx, m = _parse(after)
    with ctx:
        bodies = _steady_bodies(m)
        assert bodies, "no steady loop"
        for body in bodies:
            vmatmuls = [o for o in body if o.name == MxuMatmulOp.OPERATION_NAME]
            assert len(vmatmuls) == 1, f"{len(vmatmuls)} vmatmul(s) a body, not 1"
            at = {o: i for i, o in enumerate(body)}
            for pops, rest in _runs(body):
                push = body[max(at[o] for o in pops + rest) + 1]
                read = push.operands[0].owner
                assert read.name == "vector.transfer_read", read.name
                assert at[read] < at[pops[0]], "an operand is read after the pops before its push"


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
                        if not sched._linear(at, {})[0]:
                            continue
                        reads += 1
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
        sched.run(m)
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
func.func @f(%c: memref<1x64xf32>) {
  %z = arith.constant 0 : index
  %a = arith.constant 0 : index
  %b = arith.constant OFFSET : index
  %pad = arith.constant 0.0 : f32
  %rvl = arith.constant 8 : i64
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
    """Two pops into C at offsets 0 and 8, eight f32 each: both reads ahead of both pops, both
    writes after."""
    got = _one_block(_TWO_POPS.replace("OFFSET", "8"))
    assert got == [("transfer_read", 0), ("transfer_read", 8), ("pop", None), ("pop", None),
                   ("transfer_write", 0), ("transfer_write", 8)], got


def a_read_of_c_stays_behind_a_write_that_overlaps_it():
    """At offsets 0 and 4 the second read sees the first write's last four elements: it stays
    after that write, whatever the grouping would rather."""
    got = _one_block(_TWO_POPS.replace("OFFSET", "4"))
    assert got.index(("transfer_write", 0)) < got.index(("transfer_read", 4)), got


_TWO_MASKS = """
func.func @f(%c: memref<1x64xf32>) {
  %z = arith.constant 0 : index
  %a = arith.constant 0 : index
  %b = arith.constant 8 : index
  %pad = arith.constant 0.0 : f32
  %rvl = arith.constant 8 : i64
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
        sched.run(m)
        assert m.operation.verify()
        body = list(m.body.operations[0].regions[0].blocks[0].operations)
        lane_ids = [x for x in body if isinstance(x.operation.opview, pytorchsim.LaneIdOp)]
        assert len(lane_ids) == 2, body


CASES = [the_unit_runs_the_same_stream_the_lowering_emitted,
         a_steady_loop_reads_c_before_its_pops_and_adds_each_after_the_next_pop,
         a_steady_loop_reads_each_input_ahead_of_the_pops_before_its_push,
         a_panel_reads_its_weights_from_one_base_a_bank,
         a_read_of_c_moves_ahead_of_a_write_it_cannot_alias,
         a_read_of_c_stays_behind_a_write_that_overlaps_it,
         each_pops_lane_number_stays_its_own,
         a_head_is_pushed_before_the_other_heads_scores_are_popped,
         the_lowerings_order_keeps_the_stream_the_lowering_emitted,
         a_head_pushed_in_a_loop_goes_before_the_other_heads_pops,
         two_folds_are_pushed_ahead_of_their_pops,
         a_closed_fold_lets_the_next_on_its_xlu_go_ahead,
         no_push_comes_between_the_pops_of_a_result,
         an_exp_is_pushed_ahead_of_the_pop_before,
         an_exp_is_pushed_ahead_of_a_store_between]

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
