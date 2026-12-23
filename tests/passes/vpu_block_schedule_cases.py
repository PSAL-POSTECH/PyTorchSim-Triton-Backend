"""schedule_vpu_blocks orders a block that drives several units: the matrix unit's queues hold no more rows than the
order the ops stood in gave them, no pop goes before the push it takes, over a barrier and where a stream enters the
block filled; a run of one unit's stream keeps its order; a mask cut again and again is cut once; only a load of two or
four parts is split; what a transfer brings is read after the work that stood ahead of it; and a result pushed before
a barrier is not waited for first behind it. place_spad_addresses then cuts a source-ordered block and keeps every address.
    python3 tests/passes/vpu_block_schedule_cases.py        exit 0 iff every case holds"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
import suite_target  # noqa: E402

os.environ.setdefault("PYTORCHSIM_COMPILE_TARGET", suite_target.NAME)
from pytorchsim_triton_compiler import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.passes.conversion import place_spad_addresses as psa  # noqa: E402
from pytorchsim_triton_compiler.passes.conversion.pytorchsim_to_llvm import READ_AGAIN  # noqa: E402
from pytorchsim_triton_compiler.passes.utils.ir_utils import walk  # noqa: E402
from pytorchsim_triton_compiler.targets.tpu import pytorchsim_tpu  # noqa: E402,F401
from pytorchsim_triton_compiler.targets.tpu import schedule_vpu_blocks as svb  # noqa: E402
from pytorchsim_triton_compiler.targets.tpu.schedule_vpu_blocks import BLOCK_ORDER  # noqa: E402
from pytorchsim_triton_compiler.targets.tpu.schedule_vpu_loads import SOURCE_ORDER  # noqa: E402

pytorchsim.register()

ROWS, WORDS = 64, 32      # a bf16 matmul's rows a half, and the rows one pop takes
MATMUL = ('"pytorchsim_tpu.mxu.matmul"(%w{k}, %vl) <{{format = 3 : i64, latch = false}}> '
          ': (vector<32xi32>, i32) -> ()')
POP = ('%p{k} = "pytorchsim_tpu.mxu.pop"(%vl) <{{upper = {half}, format = 0 : i64}}> : (i32) -> vector<32xf32>\n'
       'affine.vector_store %p{k}, %c[{at}] : memref<65536xf32, 1>, vector<32xf32>')
MOVE = ('%x{k} = affine.vector_load %a[{at}] : memref<65536xi32, 1>, vector<32xi32>\n'
        '"pytorchsim_tpu.xlu.push"(%x{k}, %vl) <{{mode = "transpose"}}> : (vector<32xi32>, i32) -> ()\n'
        '%y{k} = "pytorchsim_tpu.xlu.pop"(%vl) <{{mode = "transpose"}}> : (i32) -> vector<32xi32>\n'
        'affine.vector_store %y{k}, %b[{at}] : memref<65536xi32, 1>, vector<32xi32>')
BARRIER = "func.call @barrier() : () -> ()"


def _stream(inputs, lag, filled=0, barrier=None, moves=True):
    """`inputs` matmuls, each popped `lag` behind, the block entered with `filled` in flight, a barrier before input
    `barrier`, and a cross-lane move beside each input."""
    lines, pops = [], 0

    def pop():
        nonlocal pops
        for half in ("false", "true", "false", "true"):
            lines.append(POP.format(k=pops, half=half, at=pops * WORDS))
            pops += 1

    for k in range(inputs):
        if k == barrier:
            lines.append(BARRIER)
        if k + filled >= lag:
            pop()
        lines += [f"%w{k} = affine.vector_load %a[{k * WORDS}] : memref<65536xi32, 1>, vector<32xi32>",
                  MATMUL.format(k=k)]
        if moves:
            lines.append(MOVE.format(k=k, at=32768 + k * WORDS))
    while pops < 4 * inputs:
        pop()
    return "\n".join(lines)


def _func(body):
    return ("func.func private @barrier()\n"
            "func.func @f(%a: memref<65536xi32, 1>, %b: memref<65536xi32, 1>, %c: memref<65536xf32, 1>) {\n"
            "%vl = arith.constant 32 : i32\n" + body + "\nreturn\n}\n")


def _run(body, check):
    """`check(ops before, ops after, module)` of the function around `body`, the pass run over it."""
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        m = ir.Module.parse(_func(body))
        before = [(o.name, str(o)) for o in walk(m.operation)]
        level = _most(m)
        svb.run(m)
        assert m.operation.verify()
        return check(before, level, m)


def _most(m):
    """{half: the most rows in flight} over the module's unit ops in order, from an empty queue."""
    now, most = {}, {}
    for o in walk(m.operation):
        if o.name.endswith("mxu.matmul"):
            moved = {False: ROWS, True: ROWS}
        elif o.name.endswith("mxu.pop"):
            moved = {ir.BoolAttr(o.attributes["upper"]).value: -WORDS}
        else:
            continue
        for half, n in moved.items():
            now[half] = now.get(half, 0) + n
            most[half] = max(most.get(half, 0), now[half])
    return most


def _holds_the_queues(body):
    def check(before, level, m):
        assert SOURCE_ORDER in m.operation.attributes, "nothing was ordered"
        after = _most(m)
        assert all(after[h] <= level[h] for h in level), (level, after)
        rows = {False: 0, True: 0}
        for o in walk(m.operation):
            if o.name.endswith("mxu.matmul"):
                rows = {h: n + ROWS for h, n in rows.items()}
            elif o.name.endswith("mxu.pop"):
                half = ir.BoolAttr(o.attributes["upper"]).value
                rows[half] -= WORDS
                yield rows[half]
    return _run(body, lambda *a: list(check(*a)))


def the_queues_hold_no_more_than_before():
    assert min(_holds_the_queues(_stream(40, 16))) >= 0


def a_barrier_in_the_stream_keeps_each_pop_with_its_push():
    assert min(_holds_the_queues(_stream(40, 16, barrier=20))) >= 0


def a_stream_that_enters_filled_is_not_pushed_further():
    """The first eight inputs' pops belong to pushes before the block: they wait for none of this block's."""
    left = _holds_the_queues(_stream(24, 8, filled=8))
    assert min(left) >= -8 * ROWS, min(left)


def one_units_stream_keeps_its_order():
    def check(before, level, m):
        assert SOURCE_ORDER not in m.operation.attributes
        assert [(o.name, str(o)) for o in walk(m.operation)] == before
    _run(_stream(20, 8, moves=False), check)


def _masked(trips):
    out = ["%one = arith.constant dense<1.0> : vector<32xf32>"]
    for k in range(trips):
        out += [f"%q{k} = affine.vector_load %bytes[0] : memref<4096xi8, 1>, vector<32xi8>",
                f"%t{k} = arith.trunci %q{k} : vector<32xi8> to vector<32xi1>",
                f"%v{k} = affine.vector_load %c[{k * 32}] : memref<65536xf32, 1>, vector<32xf32>",
                f"%s{k} = arith.select %t{k}, %v{k}, %one : vector<32xi1>, vector<32xf32>",
                f"affine.vector_store %s{k}, %c[{k * 32}] : memref<65536xf32, 1>, vector<32xf32>"]
    return "%bytes = memref.alloc() : memref<4096xi8, 1>\n" + MOVE.format(k=0, at=0) + "\n" + "\n".join(out)


def a_mask_cut_again_is_read_back():
    def check(before, level, m):
        ops = list(walk(m.operation))
        assert sum(o.name == "arith.cmpi" for o in ops) == 1, "the mask is cut more than once"
        assert sum(o.name == "affine.vector_load" and READ_AGAIN in o.attributes for o in ops) == 7
    _run(_masked(8), check)


def a_mask_whose_bytes_are_written_between_is_cut_again():
    write = "%z = arith.constant dense<0> : vector<32xi8>\n" \
            "affine.vector_store %z, %bytes[0] : memref<4096xi8, 1>, vector<32xi8>\n%q4 ="
    _run(_masked(8).replace("%q4 =", write), lambda before, level, m: _expect(
        sum(o.name == "arith.cmpi" for o in walk(m.operation)), 8))


def _expect(got, want):
    assert got == want, (got, want)


def a_load_of_six_registers_stays_whole():
    def load(n):
        wide = f"%u = affine.vector_load %c[0] : memref<65536xf32, 1>, vector<{n}xf32>\n" \
               f"%n = arith.negf %u : vector<{n}xf32>\n" \
               f"affine.vector_store %n, %c[4096] : memref<65536xf32, 1>, vector<{n}xf32>"
        return _run(MOVE.format(k=0, at=0) + "\n" + wide, lambda before, level, m: sorted(
            ir.VectorType(o.results[0].type).shape[0] for o in walk(m.operation)
            if o.name == "affine.vector_load" and "f32" in str(o.results[0].type)))
    assert load(48) == [48] and load(32) == [16, 16] and load(64) == [16] * 4, (load(48), load(32), load(64))


def _addresses(loads):
    """An LLVM function of `loads` loads and stores of 32 bytes each, at places a descriptor and constants give."""
    out = ["llvm.mlir.global external @spad() {addr_space = 1 : i32} : !llvm.array<4096 x f32>",
           "llvm.func @f() {", "%base = llvm.mlir.addressof @spad : !llvm.ptr<1>",
           "%none = llvm.mlir.poison : !llvm.struct<(ptr<1>, i64)>",
           "%held = llvm.insertvalue %base, %none[0] : !llvm.struct<(ptr<1>, i64)>",
           "%p = llvm.extractvalue %held[0] : !llvm.struct<(ptr<1>, i64)>", "%eight = llvm.mlir.constant(8 : i64) : i64"]
    for k in range(loads):
        out += [f"%k{k} = llvm.mlir.constant({k * 37 % 500} : i64) : i64",
                f"%i{k} = llvm.mul %k{k}, %eight : i64",
                f"%a{k} = llvm.getelementptr %p[%i{k}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f32",
                f"%v{k} = llvm.load %a{k} {{alignment = 4 : i64}} : !llvm.ptr<1> -> vector<8xf32>",
                f"%n{k} = llvm.fneg %v{k} : vector<8xf32>",
                f"llvm.store %n{k}, %a{k} {{alignment = 4 : i64}} : vector<8xf32>, !llvm.ptr<1>"]
    return "\n".join(out + ["llvm.return", "}"])


def _places(m, known):
    """The scratchpad place of each vector load and store of `m`, in order, looking through the anchors."""
    def place(v):
        o = v.owner
        if o.name == "llvm.intr.launder.invariant.group":
            return place(o.operands[0])
        got = known.value(v)
        if got is None and o.name == "llvm.getelementptr" and len(o.operands) == 1:
            buffer, byte = place(o.operands[0])
            return buffer, byte + o.attributes["rawConstantIndices"][0]
        return got
    return [place(o.operands[0 if o.name == "llvm.load" else 1]) for o in walk(m.operation)
            if o.name in ("llvm.load", "llvm.store")]


def every_address_is_the_one_it_was():
    with ir.Context() as ctx, ir.Location.unknown():
        m = ir.Module.parse(_addresses(500), ctx)
        m.operation.attributes[BLOCK_ORDER] = ir.UnitAttr.get()
        was = _places(m, psa._Known())
        assert psa.run(m) and m.operation.verify() and psa.PLACED in m.operation.attributes
        assert _places(m, psa._Known()) == was and None not in was
        blocks = list(m.body.operations[1].regions[0].blocks)
        assert len(blocks) > 3, len(blocks)
        for b in blocks:
            ops = [o.operation for o in b.operations]
            anchors = {o for o in ops if o.name == "llvm.intr.launder.invariant.group"}
            used = {x.operands[0].owner for x in ops if x.name == "llvm.getelementptr" and len(x.operands) == 1}
            assert not anchors & used, "an address is made in the block its anchor is made in"


def _is_left(text, *stated):
    with ir.Context() as ctx, ir.Location.unknown():
        m = ir.Module.parse(text, ctx)
        for name in stated:
            m.operation.attributes[name] = ir.UnitAttr.get()
        before = str(m)
        assert not psa.run(m) and str(m) == before


def a_module_in_no_order_of_ours_is_left():
    _is_left(_addresses(500))
    _is_left(_addresses(500), SOURCE_ORDER)


def a_block_with_no_fixed_address_is_left_whole():
    moving = _addresses(500).replace("@f()", "@f(%at: i64)").replace("%p[%i", "%p[%at, %i").replace(
        "(!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f32", "(!llvm.ptr<1>, i64, i64) -> !llvm.ptr<1>, !llvm.array<64 x f32>")
    _is_left(moving, BLOCK_ORDER)


def a_result_pushed_before_a_barrier_is_not_waited_for_first():
    """The pop of a move pushed right before a barrier has cycles to wait behind it: the matmul behind it goes first."""
    move = MOVE.format(k=0, at=0).split("\n")
    dot = ["%w0 = affine.vector_load %a[64] : memref<65536xi32, 1>, vector<32xi32>", MATMUL.format(k=0)] + [
        POP.format(k=k, half=half, at=k * WORDS) for k, half in enumerate(("false", "true", "false", "true"))]
    body = [f"%{name}own = memref.alloc() : memref<65536x{t}, 1>" for name, t in (("a", "i32"), ("b", "i32"), ("c", "f32"))]
    body += [line.replace(" %a[", " %aown[").replace(" %b[", " %bown[").replace(" %c[", " %cown[")
             for line in [*move[:2], BARRIER, *move[2:], *dot]]

    def check(before, level, m):
        names = [o.name.split(".", 1)[-1] for o in walk(m.operation)]
        assert names.index("mxu.matmul") < names.index("xlu.pop"), names
    _run("\n".join(body), check)


LOAD = """"pytorchsim.transfer"(%x, %c0, %s, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>,
    dram_arg = 0 : i64, dram_stride = [1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
    : (memref<65536xf32>, index, memref<256xf32, 1>, index, index) -> ()"""


def what_a_transfer_brings_is_read_after_what_stood_ahead():
    """A pop with cycles to wait for, and then the first read of what a transfer brings: its wait goes behind the pop."""
    read = "%r = affine.vector_load %s[0] : memref<256xf32, 1>, vector<16xf32>\n" \
           "affine.vector_store %r, %s[64] : memref<256xf32, 1>, vector<16xf32>"
    body = ["%x = memref.alloc() : memref<65536xf32>", "%s = memref.alloc() : memref<256xf32, 1>",
            "%own = memref.alloc() : memref<65536xi32, 1>", "%c0 = arith.constant 0 : index", LOAD,
            MOVE.format(k=0, at=0).replace("%b[", "%own["), read]

    def check(before, level, m):
        names = [o.name + (":" + str(o.operands[0].type) if o.name == "affine.vector_load" else "") for o in walk(m.operation)]
        assert SOURCE_ORDER in m.operation.attributes, "nothing was ordered"
        assert names.index("pytorchsim_tpu.xlu.pop") < names.index("affine.vector_load:memref<256xf32, 1>"), names
    _run("\n".join(body), check)


CASES = [the_queues_hold_no_more_than_before,
         a_barrier_in_the_stream_keeps_each_pop_with_its_push,
         a_stream_that_enters_filled_is_not_pushed_further,
         one_units_stream_keeps_its_order,
         a_mask_cut_again_is_read_back,
         a_mask_whose_bytes_are_written_between_is_cut_again,
         a_load_of_six_registers_stays_whole,
         a_result_pushed_before_a_barrier_is_not_waited_for_first,
         what_a_transfer_brings_is_read_after_what_stood_ahead,
         every_address_is_the_one_it_was,
         a_block_with_no_fixed_address_is_left_whole,
         a_module_in_no_order_of_ours_is_left]

if __name__ == "__main__":
    failed = 0
    for case in CASES:
        try:
            case()
            print("PASS ", case.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL ", case.__name__, "--", repr(e)[:300])
    sys.exit(1 if failed else 0)
