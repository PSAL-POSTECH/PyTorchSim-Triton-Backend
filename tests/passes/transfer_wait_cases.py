"""Every transfer is async and takes one wait before its tile is first read, at its own loop depth: a
wait at a reader inside a loop the transfer is not in would cut that loop into one block a trip for the
TOG -- 4097 blocks for a 1x2048x2048 matrix-vector product.
    python3 tests/passes/transfer_wait_cases.py        exit 0 iff every case holds"""
import functools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.contract import machine
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import place_waits
from pytorchsim_triton_compiler.support import ir_utils
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.dialect.pytorchsim import TransferOp, WaitOp  # noqa: E402

_MOD = """
module {{
  memref.global "private" @spad : memref<8x16xf32, 1>
  func.func @f(%x: memref<65536xf32>) -> f32 {{
    %c0 = arith.constant 0 : index
    %s = memref.get_global @spad : memref<8x16xf32, 1>
    "pytorchsim.transfer"(%x, %c0, %s, %c0, %c0) <{{async = true, direction = #pytorchsim<direction load>,
        dram_arg = 0 : i64,
        dram_strides = [16, 1]{subtile}, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}}>
        : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
    %z = arith.constant 0.0 : f32
    %r = affine.for %i = 0 to 8 iter_args(%acc = %z) -> (f32) {{
      %v = affine.load %s[%i, 0] : memref<8x16xf32, 1>
      %n = arith.addf %acc, %v : f32
      affine.yield %n : f32
    }}
    return %r : f32
  }}
}}
"""


_KEPT = []    # the modules _run parsed, alive while a case walks the ops it returned


def _run(subtile=""):
    from mlir.ir import Module
    module = Module.parse(_MOD.format(subtile=subtile))
    _KEPT.append(module)
    place_waits.run(module)
    assert module.operation.verify()
    ops = list(ir_utils.walk(module.operation))
    return ([o for o in ops if o.name == TransferOp.OPERATION_NAME][0],
            [o for o in ops if o.name == WaitOp.OPERATION_NAME])


def a_whole_transfer_takes_one_wait_before_the_loop_that_reads_it():
    """Breaks if the wait of a tile moved once sits inside the loop reading it (one TOG block a trip)."""
    tx, waits = _run()
    assert len(waits) == 1, waits
    after = list(waits[0].block.operations)
    nxt = after[[o.operation for o in after].index(waits[0]) + 1]
    assert waits[0].parent.name == "func.func" and nxt.name == "affine.for", (waits[0].parent.name, nxt.name)


def a_subtiled_transfer_takes_its_semaphore_and_one_wait_for_what_it_signals():
    """Breaks if pytorchsim-legalize-transfers leaves the transfer on the semaphore it came with, waits on
    another one, or waits for other than what the transfer signals (moved_shape: its 4x16 subtile)."""
    tx, waits = _run(", chunk_sizes = [4, 16]")
    semaphore = tx.operands[pytorchsim.operand_number(tx, "semaphore")]
    assert len(waits) == 1, waits
    assert semaphore != tx.operands[pytorchsim.operand_number(tx, "dram_offset")], "semaphore not assigned"
    assert waits[0].opview.semaphore == semaphore, (waits[0], semaphore)
    assert _amount(waits[0]) == 4 * 16, _amount(waits[0])


_VIEWED = """
module {
  memref.global "private" @spad : memref<8x16xf32, 1>
  func.func @f(%x: memref<65536xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %s = memref.get_global @spad : memref<8x16xf32, 1>
    %v = memref.subview %s[0, 0] [8, 16] [1, 1]
        : memref<8x16xf32, 1> to memref<8x16xf32, strided<[16, 1]>, 1>
    "pytorchsim.transfer"(%x, %c0, %v, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>,
        dram_arg = 0 : i64,
        dram_strides = [16, 1], chunk_sizes = [4, 16],
        operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<65536xf32>, index, memref<8x16xf32, strided<[16, 1]>, 1>, index, index) -> ()
    %r = affine.load %v[0, 0] : memref<8x16xf32, strided<[16, 1]>, 1>
    return %r : f32
  }
}
"""


def a_subtiled_transfers_wait_lands_in_the_buffer_its_tile_views():
    """Breaks if pytorchsim-legalize-transfers builds a wait that leaves out its transfer's tile or DRAM, or names
    the view and not its buffer."""
    from mlir.ir import Module
    module = Module.parse(_VIEWED)
    place_waits.run(module)
    assert module.operation.verify()
    ops = list(ir_utils.walk(module.operation))
    spad = [o for o in ops if o.name == "memref.get_global"][0].results[0]
    waits = [o for o in ops if o.name == WaitOp.OPERATION_NAME]
    dram = [o for o in ops if o.name == TransferOp.OPERATION_NAME][0].opview.dram
    assert len(waits) == 1 and list(waits[0].opview.in_flight_buffers) == [spad, dram], waits


_LOOPED = """
module {{
  func.func @f(%y: memref<65536xf32>) {{
    %c0 = arith.constant 0 : index
    %z = arith.constant 0.0 : f32
    %s = memref.alloc() : memref<8x16xf32, 1>
    {loop_open}
      linalg.fill ins(%z : f32) outs(%s : memref<8x16xf32, 1>)
      "pytorchsim.transfer"(%y, %c0, %s, %c0, %c0) <{{async = true,
          direction = #pytorchsim<direction store>, dram_arg = 0 : i64,
          dram_strides = [16, 1], chunk_sizes = [4, 16],
          operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}}>
          : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
    {loop_close}
    return
  }}
}}
"""

_COUNTED = ("affine.for %i = 0 to 3 {", "}")


def _looped(loop):
    from mlir.ir import Module
    module = Module.parse(_LOOPED.format(loop_open=loop[0], loop_close=loop[1]))
    place_waits.run(module)
    assert module.operation.verify()
    ops = list(ir_utils.walk(module.operation))
    return module, ops, [o for o in ops if o.name == WaitOp.OPERATION_NAME]


def _amount(wait):
    from mlir.ir import IntegerAttr
    return IntegerAttr(wait.opview.amount.owner.attributes["value"]).value


def a_looped_store_waits_before_the_next_trips_writer_and_once_more_before_the_return():
    """Breaks if the store's last trip is still in flight when the function returns (no tail wait),
    or if the wait before the next trip's writer is lost."""
    _m, ops, waits = _looped(_COUNTED)
    loop = [o for o in ops if o.name == "affine.for"][0]
    inner = [w for w in waits if w.parent.name == "affine.for"]
    tail = [w for w in waits if w.parent.name == "func.func"]
    assert len(inner) == 1 and inner[0].parent == loop, waits
    assert list(inner[0].block.operations)[0] == inner[0], "not before the trip's writer"
    assert len(tail) == 1, waits
    after = list(tail[0].block.operations)
    i = after.index(tail[0])
    assert after[i + 1].name == "func.return", after[i + 1]
    assert _amount(tail[0]) == 4 * 16 == _amount(inner[0]), (_amount(tail[0]), _amount(inner[0]))
    store = [o for o in ops if o.name == TransferOp.OPERATION_NAME][0].opview
    assert list(tail[0].opview.in_flight_buffers) == [store.sram, store.dram]


def a_store_no_writer_follows_waits_before_the_return():
    """Breaks if an async store nothing writes after keeps no wait: the buffer's life would end with the transfer still
    reading it."""
    _m, ops, waits = _looped(("", ""))
    assert len(waits) == 1, waits
    after = list(waits[0].block.operations)
    assert after[after.index(waits[0]) + 1].name == "func.return"
    assert _amount(waits[0]) == 64


def a_store_in_an_uncounted_loop_waits_at_the_end_of_each_trip():
    """Breaks if pytorchsim-legalize-transfers states a tail wait whose batch is not a constant, or leaves a
    store in flight at the return: past a loop of no constant trip count each trip's store is waited at
    the body's end."""
    _m, ops, waits = _looped(("%c1 = arith.constant 1 : index\n    %u = \"test.n\"() : () -> index\n"
                              "    scf.for %i = %c0 to %u step %c1 {", "}"))
    assert len(waits) == 1, waits
    body = list(waits[0].block.operations)
    assert body[body.index(waits[0]) + 1].name == "scf.yield", body[body.index(waits[0]) + 1]
    assert _amount(waits[0]) == 64, _amount(waits[0])


_STEP = """
module {
  memref.global "private" @a : memref<8x16xf32, 1>
  memref.global "private" @b : memref<8x16xf32, 1>
  func.func @f(%x: memref<65536xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %a = memref.get_global @a : memref<8x16xf32, 1>
    %b = memref.get_global @b : memref<8x16xf32, 1>
    "pytorchsim.transfer"(%x, %c0, %a, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64,
        dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
    "pytorchsim.transfer"(%x, %c0, %b, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64,
        dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
    %u = affine.load %a[0, 0] : memref<8x16xf32, 1>
    %v = arith.addf %u, %u : f32
    %w = affine.load %b[0, 0] : memref<8x16xf32, 1>
    %r = arith.addf %v, %w : f32
    return %r : f32
  }
}
"""


def whole_loads_started_together_are_waited_before_the_first_of_them_is_read():
    """Breaks if the compute reading one whole-tile load overlaps another started with it: the v6e waits a
    step's operands before its body (attention decode's V under QK made the simulator faster than the v6e)."""
    from mlir.ir import Module
    module = Module.parse(_STEP)
    _KEPT.append(module)
    place_waits.run(module)
    ops = [o for o in ir_utils.walk(module.operation) if o.name in (WaitOp.OPERATION_NAME, "affine.load")]
    assert [o.name for o in ops] == [WaitOp.OPERATION_NAME] * 2 + ["affine.load"] * 2, [o.name for o in ops]


_GATHER = """
module {
  memref.global "private" @i : memref<8xi64, 1>
  memref.global "private" @g : memref<8x16xf32, 1>
  func.func @f(%x: memref<65536xf32>, %y: memref<65536xi64>) -> f32 {
    %c0 = arith.constant 0 : index
    %i = memref.get_global @i : memref<8xi64, 1>
    %g = memref.get_global @g : memref<8x16xf32, 1>
    "pytorchsim.transfer"(%y, %c0, %i, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 1 : i64,
        dram_strides = [1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<65536xi64>, index, memref<8xi64, 1>, index, index) -> ()
    "pytorchsim.transfer"(%x, %c0, %g, %c0, %c0, %i) <{async = true,
        direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [0, 1], gather_dim = 0 : i64,
        offset_stride = 16 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 0, 0, 0, 0>}>
        : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index, memref<8xi64, 1>) -> ()
    %u = affine.load %g[0, 0] : memref<8x16xf32, 1>
    return %u : f32
  }
}
"""


def a_gather_waits_after_it_starts_not_where_its_indices_are_read():
    """Breaks if a gather joins the whole loads before it: it is the first read of its indices' load, so
    a wait of its own placed there would come before the gather starts (TOGSim: a wait no load signaled)."""
    from mlir.ir import Module
    module = Module.parse(_GATHER)
    _KEPT.append(module)
    place_waits.run(module)
    ops = [o.name for o in ir_utils.walk(module.operation)
           if o.name in (WaitOp.OPERATION_NAME, TransferOp.OPERATION_NAME, "affine.load")]
    assert ops == [TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME, TransferOp.OPERATION_NAME,
                   WaitOp.OPERATION_NAME, "affine.load"], ops


def a_wait_that_leaves_out_a_buffer_of_its_transfer_is_refused():
    """Breaks if a gather's wait does not name its indices, or if verify_waits takes a wait that leaves them
    out: their buffer could be written with the gather still reading it."""
    from mlir.ir import Module, Operation
    module = Module.parse(_GATHER)
    _KEPT.append(module)
    place_waits.run(module)
    place_waits.verify_waits(module)
    ops = list(ir_utils.walk(module.operation))
    gather = [o for o in ops if o.name == TransferOp.OPERATION_NAME][1].opview
    wait = [o for o in ops if o.name == WaitOp.OPERATION_NAME][1]
    assert list(wait.opview.in_flight_buffers) == [gather.sram, gather.dram, gather.gather_indices], wait
    from mlir.ir import InsertionPoint
    Operation.create(wait.name, operands=list(wait.operands)[:4], ip=InsertionPoint(wait), loc=wait.location)
    wait.erase()
    try:
        place_waits.verify_waits(module)
    except RuntimeError as e:
        assert "does not name" in str(e), e
        return
    raise AssertionError("a wait that leaves out its gather's indices was taken")


_BRANCHED = """
module {
  memref.global "private" @spad : memref<8x16xf32, 1>
  func.func @f(%x: memref<65536xf32>, %p: i1) -> f32 {
    %c0 = arith.constant 0 : index
    %s = memref.get_global @spad : memref<8x16xf32, 1>
    "pytorchsim.transfer"(%x, %c0, %s, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>,
        dram_arg = 0 : i64,
        dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
    %r = scf.if %p -> (f32) {
      %a = affine.load %s[0, 0] : memref<8x16xf32, 1>
      scf.yield %a : f32
    } else {
      %b = affine.load %s[1, 0] : memref<8x16xf32, 1>
      scf.yield %b : f32
    }
    return %r : f32
  }
}
"""


def a_tile_both_arms_of_a_branch_read_is_waited_before_the_branch():
    """Breaks if the wait sits in the arm holding the first read: the other arm reads the tile unwaited,
    and its program ends with the load in flight (togsim.hpp refuses the TOG)."""
    from mlir.ir import Module
    module = Module.parse(_BRANCHED)
    _KEPT.append(module)
    place_waits.run(module)
    assert module.operation.verify()
    waits = [o for o in ir_utils.walk(module.operation) if o.name == WaitOp.OPERATION_NAME]
    assert len(waits) == 1, waits
    after = list(waits[0].block.operations)
    nxt = after[[o.operation for o in after].index(waits[0]) + 1]
    assert waits[0].parent.name == "func.func" and nxt.name == "scf.if", (waits[0].parent.name, nxt.name)


_NEXT_TRIP = """
module {
  memref.global "private" @a : memref<8x16xf32, 1>
  memref.global "private" @b : memref<8x16xf32, 1>
  func.func @f(%x: memref<65536xf32>, %n: index) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0.0 : f32
    %a = memref.get_global @a : memref<8x16xf32, 1>
    %b = memref.get_global @b : memref<8x16xf32, 1>
    "pytorchsim.transfer"(%x, %c0, %a, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64,
        dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
      "pytorchsim.transfer"(%x, %c0, %b, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64,
          dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
          : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
      %u = memref.load %a[%c0, %c0] : memref<8x16xf32, 1>
      %v = arith.addf %acc, %u : f32
      "pytorchsim.transfer"(%x, %c0, %a, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64,
          dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
          : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
      %w = memref.load %b[%c0, %c0] : memref<8x16xf32, 1>
      %s = arith.addf %v, %w : f32
      scf.yield %s : f32
    }
    %t = memref.load %a[%c0, %c0] : memref<8x16xf32, 1>
    %o = arith.addf %r, %t : f32
    return %o : f32
  }
}
"""


def a_tile_loaded_for_the_next_trip_is_waited_at_the_end_of_this_one():
    """Breaks if a tile a loop loads for its next trip is waited past the loop, where only a later reader stands (the
    next trip reads it in flight), or with this trip's own tile (no compute overlaps the load)."""
    from mlir.ir import Module
    module = Module.parse(_NEXT_TRIP)
    _KEPT.append(module)
    place_waits.run(module)
    assert module.operation.verify()
    loop = [o for o in ir_utils.walk(module.operation) if o.name == "scf.for"][0]
    names = [o.operation.name for o in loop.regions[0].blocks[0].operations if "constant" not in o.operation.name]
    want = [TransferOp.OPERATION_NAME, "memref.load", "arith.addf", TransferOp.OPERATION_NAME,
            WaitOp.OPERATION_NAME, "memref.load", "arith.addf", WaitOp.OPERATION_NAME, "scf.yield"]
    assert names == want, names
    entry = [o.operation.name for o in loop.block.operations]
    assert entry[entry.index("scf.for") - 1] == WaitOp.OPERATION_NAME and entry.count(WaitOp.OPERATION_NAME) == 1, entry


_TWO_LOADS = """
module {
  memref.global "private" @a : memref<ROWSx16xf32, 1>
  memref.global "private" @b : memref<8x16xf32, 1>
  func.func @f(%x: memref<65536xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %a = memref.get_global @a : memref<ROWSx16xf32, 1>
    %b = memref.get_global @b : memref<8x16xf32, 1>
    "pytorchsim.transfer"(%x, %c0, %a, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64,
        dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<65536xf32>, index, memref<ROWSx16xf32, 1>, index, index) -> ()
    %at = arith.constant 128 : index
    "pytorchsim.transfer"(%x, %at, SECOND, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64,
        dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
        : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
    READS
    %s = arith.addf %u, %v : f32
    return %s : f32
  }
}
"""


def a_load_needed_sooner_starts_before_those_no_smaller():
    """Breaks if a tile needed second is moved ahead of the one needed first, if the one needed first holds back a
    smaller one, if two loads of one buffer, or two stores, trade places (a tile would hold the first one's data), or if
    a load is moved over a store, which may write what it reads."""
    from mlir.ir import Module
    reads = ["%u = memref.load %b[%c0, %c0] : memref<8x16xf32, 1>",
             "%v = memref.load %a[%c0, %c0] : memref<ROWSx16xf32, 1>"]

    def starts(second, rows, reads=reads):
        text = _TWO_LOADS.replace("SECOND", second).replace("READS", "\n    ".join(reads)).replace("ROWS", str(rows))
        module = Module.parse(text)
        _KEPT.append(module)
        place_waits.run(module)
        assert module.operation.verify()
        return [ir_utils.const_int(o.opview.dram_offset) for o in ir_utils.walk(module.operation)
                if o.name == TransferOp.OPERATION_NAME]

    for second, rows, want in (("%b", 8, [128, 0]), ("%b", 16, [128, 0]), ("%b", 4, [0, 128]), ("%a", 8, [0, 128])):
        assert starts(second, rows) == want, (second, rows, starts(second, rows))
    assert starts("%b", 8, reads[::-1]) == [0, 128], "two loads needed in their order traded places"

    for body, want, why in (
            ([_move("store", "%s"), _move("store", "%t"), _write("%t"), _write("%s")], "st", "two stores traded places"),
            ([_move("load", "%s"), _move("store", "%h"), _move("load", "%t"), _read("%t"), _read("%s")], "sht",
             "a load was moved over a store")):
        placed = _place(*body)
        ops = list(ir_utils.walk(placed.operation))
        made = [o.results[0] for o in ops if o.name == "memref.alloc"]
        sent = [o.opview.sram for o in ops if o.name == TransferOp.OPERATION_NAME]
        assert sent == [made["sthi".index(name)] for name in want], why


_MASKED_LOAD = """
module {
  memref.global "private" @spad : memref<8x16xf32, 1>
  memref.global "private" @other : memref<8x16xf32, 1>
  func.func @f(%x: memref<65536xf32>, %rows: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %n = arith.constant 128 : index
    %s = memref.get_global @spad : memref<8x16xf32, 1>
    %t = memref.get_global @other : memref<8x16xf32, 1>
    "pytorchsim.transfer"(%x, %c0, %s, %c0, %c0, %c0, %rows) <{async = true, bounded_dims = [0], direction = #pytorchsim<direction load>,
        dram_arg = 0 : i64, dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 2, 0, 0, 0>}>
        : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index, index, index) -> ()
    BEFORE
    affine.for %i = 0 to 8 {
      INSIDE
      "pytorchsim.transfer"(%x, %c0, %t, %c0, %c1) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64,
          dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
          : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
      "pytorchsim.wait"(%c1, %n, %t) : (index, index, memref<8x16xf32, 1>) -> ()
    }
    return
  }
}
"""


def a_masked_load_is_sized_by_its_bounds_wherever_its_wait_is():
    """The TOG sizes a masked load by its bounds, its wait in a block where they are defined or not."""
    from mlir.ir import Module
    from pytorchsim_triton_compiler.support.descriptor import run_time_sized_axes
    wait = '"pytorchsim.wait"(%c0, %n, %s) : (index, index, memref<8x16xf32, 1>) -> ()'
    for before, inside in ((wait, ""), ("", wait)):
        module = Module.parse(_MASKED_LOAD.replace("BEFORE", before).replace("INSIDE", inside))
        load = next(o for o in ir_utils.walk(module.operation) if ir_utils.name_of(o) == TransferOp.OPERATION_NAME)
        got = run_time_sized_axes(load, [8, 16], 0)
        assert got == [0], (before, inside, got)


_WINDOWS = """
module {
  memref.global "private" @a : memref<512x32xf32, 1>
  func.func @f(%x: memref<65536xf32>, %n: index) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0.0 : f32
    %a = memref.get_global @a : memref<512x32xf32, 1>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
      LOADS
      %READ
      scf.yield %s : f32
    }
    return %r : f32
  }
}
"""


def _load_window(name, rows, columns, stride, offset, part=None):
    """A load into the window `name` of %a: `rows` rows, `stride` elements from one to the next, from `offset` on; of the
    rows `part` (first, end) alone."""
    shape, at = f"{rows}x{columns}xf32", "?" if offset == "%n" else offset
    window = f"memref<{shape}, strided<[{stride}, 1], offset: {at}>, 1>"
    return (f"{name} = memref.reinterpret_cast %a to offset: [{offset}], sizes: [{rows}, {columns}], strides: "
            f"[{stride}, 1] : memref<512x32xf32, 1> to {window}\n"
            f'"pytorchsim.transfer"(%x, %c0, {name}, %c0, %c0) <{{async = true, direction = '
            f"#pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [16, 1], operandSegmentSizes = "
            f"array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>"
            + (f", subview = [array<i64: {part[0]}, {part[1]}>, array<i64>]" if part else "")
            + f"}}> : (memref<65536xf32>, index, {window}, index, index) -> ()")


def _windows(read, first=(8, 16, 32, 0), second=(8, 16, 32, 16)):
    from mlir.ir import Module
    module = Module.parse(_WINDOWS.replace("%READ", read).replace(
        "LOADS", _load_window("%p", *first) + "\n" + _load_window("%q", *second)))
    _KEPT.append(module)
    place_waits.run(module)
    assert module.operation.verify()
    loop = [o for o in ir_utils.walk(module.operation) if o.name == "scf.for"][0]
    kinds = (TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME, "memref.load")
    return [o.operation.name for o in loop.regions[0].blocks[0].operations if o.operation.name in kinds]


_READ_WHOLE = "%u = memref.load %a[%c0, %c0] : memref<512x32xf32, 1>\n      %s = arith.addf %acc, %u : f32"


def loads_into_two_windows_of_a_buffer_are_waited_before_the_buffer_is_read():
    """Breaks if a load into a window of a buffer (memref.reinterpret_cast) takes no wait, or one past the read: what
    reads the buffer itself is a reader of each window."""
    got = _windows(_READ_WHOLE)
    assert got == [TransferOp.OPERATION_NAME] * 2 + [WaitOp.OPERATION_NAME] * 2 + ["memref.load"], got


def a_load_is_waited_before_one_into_a_window_that_may_hold_its_elements_starts():
    """Breaks if a window's rows past the lanes, which lie behind the first ones of each lane, are left out of it, if one
    that begins where only the run knows is taken to lie apart from another, or if other rows of two windows are."""
    lanes = machine.VECTORLANE_SIZE
    for first, second in (((2 * lanes, 8, 8, 0), (8, 8, 8, 8)), ((8, 16, 32, 0), (8, 16, 32, "%n")),
                          ((2 * lanes, 8, 8, 0, (lanes, 2 * lanes)), (8, 8, 8, 8, (0, 8)))):
        got = _windows(_READ_WHOLE, first, second)
        assert got == [TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME] * 2 + ["memref.load"], got


def loads_into_windows_side_by_side_in_each_row_are_in_flight_together():
    """Breaks if two windows of a buffer, in two rounds of the lanes each, hold one another's bytes because the first
    and the last of either lie around the other's; or if two that share a column, or one that runs into the next row,
    are taken to lie apart."""
    lanes = machine.VECTORLANE_SIZE
    together = [TransferOp.OPERATION_NAME] * 2 + [WaitOp.OPERATION_NAME] * 2 + ["memref.load"]
    in_turn = [TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME] * 2 + ["memref.load"]
    for first, second, want in (((2 * lanes, 8, 16, 0), (2 * lanes, 8, 16, 8), together),
                                ((2 * lanes, 8, 16, 0), (2 * lanes, 8, 16, 7), in_turn),
                                ((2 * lanes, 8, 16, 0), (2 * lanes, 8, 16, 12), in_turn)):
        got = _windows(_READ_WHOLE, first, second)
        assert got == want, (first, second, got)


def a_window_a_loop_moves_along_the_rows_lies_beside_one_after_it():
    """Breaks if the range of the start a loop gives its window (its counter's element over the columns of a row) is not
    known: the load after the loop would wait for all of the loop's."""
    from mlir.ir import Module
    lanes = machine.VECTORLANE_SIZE
    module = Module.parse("""
module {
  memref.global "private" @a : memref<512x32xf32, 1>
  func.func @f(%x: memref<65536xf32>) -> f32 {
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c16_i32 = arith.constant 16 : i32
    %c64 = arith.constant 64 : index
    %a = memref.get_global @a : memref<512x32xf32, 1>
    scf.for %i = %c0_i32 to %c16_i32 step %c8_i32 : i32 {
      %row = arith.index_cast %i : i32 to index
      %element = arith.muli %row, %c64 : index
      %n = arith.divui %element, %c64 : index
      LOOPED
    }
    AFTER
    %s = memref.load %a[%c0, %c0] : memref<512x32xf32, 1>
    return %s : f32
  }
}""".replace("LOOPED", _load_window("%p", 2 * lanes, 8, 32, "%n")).replace(
        "AFTER", _load_window("%q", 2 * lanes, 8, 32, 16)))
    _KEPT.append(module)
    place_waits.run(module)
    kinds = ("scf.for", TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME, "memref.load")
    body = [o for o in ir_utils.walk(module.operation) if o.name == "func.func"][0].regions[0].blocks[0].operations
    got = [o.operation.name for o in body if o.operation.name in kinds]
    assert got == ["scf.for", TransferOp.OPERATION_NAME] + [WaitOp.OPERATION_NAME] * 2 + ["memref.load"], got


def a_load_into_a_window_nothing_reads_is_waited_behind_its_loads():
    """Breaks (KeyError) if the next trip's first use of a window is looked up by the window, not by its buffer, or if
    loads nothing reads are left in flight at the trip's end."""
    got = _windows("%s = arith.addf %acc, %acc : f32")
    assert got == [TransferOp.OPERATION_NAME] * 2 + [WaitOp.OPERATION_NAME] * 2, got


_ORDERED = """
module {
  func.func @f(%x: memref<65536xf32>, %n: index, %p: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0.0 : f32
    %o = arith.constant 0 : i64
    %w = arith.constant dense<0.0> : vector<4xf32>
    %j = arith.constant dense<0> : vector<2xi32>
    %s = memref.alloc() : memref<8x16xf32, 1>
    %t = memref.alloc() : memref<8x16xf32, 1>
    %h = memref.alloc() : memref<8x16xbf16, 1>
    %b = memref.reinterpret_cast %h to offset: [0], sizes: [1, 16], strides: [16, 1]
        : memref<8x16xbf16, 1> to memref<1x16xbf16, strided<[16, 1]>, 1>
    %k = "pytorchsim_tpu.packed_view"(%b)
        : (memref<1x16xbf16, strided<[16, 1]>, 1>) -> memref<1x8xi32, strided<[8, 1]>, 1>
    %i = memref.alloc() : memref<8xi64, 1>
    %v = memref.subview %s[0, 0] [8, 16] [1, 1] : memref<8x16xf32, 1> to memref<8x16xf32, strided<[16, 1]>, 1>
    BODY
    return
  }
}
"""

_BUFFERS = {"%s": "memref<8x16xf32, 1>", "%t": "memref<8x16xf32, 1>", "%i": "memref<8xi64, 1>",
            "%v": "memref<8x16xf32, strided<[16, 1]>, 1>", "%h": "memref<8x16xbf16, 1>"}


def _write(buffer):
    return f"linalg.fill ins({'%o : i64' if buffer == '%i' else '%z : f32'}) outs({buffer} : {_BUFFERS[buffer]})"


def _read(buffer):
    return f'"test.use"({buffer}) : ({_BUFFERS[buffer]}) -> ()'


def _move(direction, tile, by_indices=False, rows=None, columns=None):
    """A transfer of `tile`, a gather or a scatter by the indices %i when `by_indices`; of its `rows` (first, end) or
    `columns` (the first one's value, how many)."""
    gathered = "[0, 1], gather_dim = 0 : i64, offset_stride = 16 : i64" if by_indices else "[16, 1]"
    gathered += "" if rows is None else f", subview = [array<i64: {rows[0]}, {rows[1]}>, array<i64>]"
    first, count = columns or ("%c0", None)
    gathered += "" if count is None else f", chunk_sizes = [8, {count}]"
    return (f'"pytorchsim.transfer"(%x, %c0, {tile}, {first}, %c0{", %i" * by_indices}) <{{async = true, '
            f'direction = #pytorchsim<direction {direction}>, dram_arg = 0 : i64, dram_strides = {gathered}, '
            f'operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, {int(by_indices)}, 0, 0, 0, 0>}}> : (memref<65536xf32>, '
            f'index, {_BUFFERS[tile]}, index, index{", " + _BUFFERS["%i"] if by_indices else ""}) -> ()')


def _loop(*body, trips=3):
    """A loop of `trips` trips; None: a number of them that is not known."""
    count = f"%l{sum(line.count('for %l') for line in body)}"
    head = f"scf.for {count} = %c0 to %n step %c1" if trips is None else f"affine.for {count} = 0 to {trips}"
    return "\n".join([head + " {", *body, "}"])


def _branch(taken, other):
    return "\n".join(["scf.if %p {", *taken, "} else {", *other, "}"])


def _while(condition, body):
    return "\n".join(["scf.while : () -> () {", *condition, "scf.condition(%p)", "} do {", *body, "scf.yield", "}"])


def _place(*body):
    """The program of `body` with its waits placed."""
    from mlir.ir import Module
    module = Module.parse(_ORDERED.replace("BODY", "\n".join(body)))
    place_waits.run(module)
    assert module.operation.verify()
    return module


def _get_unwaited(*body):
    """(op, transfer) for each op of the program that touches, with the transfer in flight, what it writes, or writes
    what it reads, and each wait for a load that comes with none in flight, on any way through the program."""
    module, found = _place(*body), []
    loads = {op.opview.semaphore for op in ir_utils.walk(module.operation)
             if op.name == TransferOp.OPERATION_NAME and pytorchsim.is_load(op)}
    body = [o for o in ir_utils.walk(module.operation) if o.name == "func.func"][0].regions[0].blocks[0]
    left = {t for way in _run_block(body, [()], loads, found) for t in way}
    return list(dict.fromkeys(f"{op} | {transfer}" for op, transfer in found)) + [f"never waited: {t}" for t in left]


def _run_block(block, ways, loads, found):
    """The transfers in flight behind `block` on each way there, `ways` being those in front of it: its ops run one
    after another, a loop's body three times (one of no known number of trips from none to three; a while's condition
    once more), a branch's arms each on a way of its own."""
    for op in [ir_utils.op_of(o) for o in block.operations]:
        if op.name == "scf.while":
            condition, body = (region.blocks[0] for region in op.regions)
            trips = [_run_block(condition, ways, loads, found)]
            for _ in range(3):
                trips.append(_run_block(condition, _run_block(body, trips[-1], loads, found), loads, found))
            ways = sum(trips, [])
        elif op.name in ("affine.for", "scf.for"):
            trips = [ways]
            for _ in range(3):
                trips.append(_run_block(op.regions[0].blocks[0], trips[-1], loads, found))
            ways = trips[-1] if op.name == "affine.for" else sum(trips, [])
        elif op.name == "scf.if":
            ways = [way for arm in op.regions for way in _run_block(arm.blocks[0], ways, loads, found)]
        else:
            ways = [_run_op(op, way, loads, found) for way in ways]
        ways = list(dict.fromkeys(ways))
    return ways


def _run_op(op, flying, loads, found):
    """The transfers in flight behind `op`, `flying` being those in front of it."""
    if op.name == WaitOp.OPERATION_NAME:
        left = tuple(t for t in flying if t.opview.semaphore != op.opview.semaphore)
        found += [(op, "no load in flight")] * (left == flying and op.opview.semaphore in loads)
        return left
    found += [(op, t) for t in flying if t != op and _touches(op, t)]
    return flying + (op,) * (op.name == TransferOp.OPERATION_NAME and op not in flying)


def _touches(op, transfer):
    from types import SimpleNamespace
    tx = transfer.opview
    written, read = (tx.sram, tx.gather_indices) if pytorchsim.is_load(transfer) else (None, tx.sram)
    read = {pytorchsim.view_root(b) for b in (read, tx.gather_indices) if b is not None}
    for i, value in enumerate(op.operands):
        if not ir_utils.is_memref(value):
            continue
        use, root = SimpleNamespace(operand_number=i), pytorchsim.view_root(value)
        writes = ir_utils.writes_through_this_operand(op, use)
        if root in read and writes:
            return True
        if written is not None and root == pytorchsim.view_root(written) \
                and (writes or ir_utils.reads_through_this_operand(op, use)):
            return True
    return False


def a_transfer_is_waited_before_what_it_reads_is_written_through_any_view():
    """Breaks if a store through a view of a buffer is still in flight when the buffer is written, or a gather or a
    scatter when its indices are."""
    for body in ([_write("%s"), _move("store", "%v"), _write("%s"), _move("store", "%s")],
                 [_write("%i"), _move("load", "%s", by_indices=True), _write("%i"), _read("%s")],
                 [_write("%i"), _write("%s"), _move("store", "%s", by_indices=True), _write("%i")]):
        assert not _get_unwaited(*body), _get_unwaited(*body)


def a_store_in_a_loop_is_waited_before_a_next_trip_of_any_loop_around_it_writes_its_buffer():
    """Breaks if a store is waited only behind its loop because the buffer is written there too, only at the end of an
    uncounted loop around its own, or not where the loop around its own writes the buffer."""
    fill, store = _write("%s"), _move("store", "%s")
    for body in ([_loop(fill, _move("store", "%v"))],
                 [fill, _loop(_write("%i"), _move("store", "%s", by_indices=True))],
                 [_loop(fill, store), fill, store],
                 [_loop(_loop(fill, store), trips=None)],
                 [_loop(fill, _loop(store))]):
        assert not _get_unwaited(*body), _get_unwaited(*body)


def a_load_is_waited_in_the_loop_whose_next_trip_reads_its_tile():
    """Breaks if a tile loaded ahead is looked up by the view it is loaded through, or if the next trip that reads it
    is that of a loop around the load's own, or if only the last trip's gather is waited and the indices are written."""
    read = _read("%s")
    for body in ([_move("load", "%v"), _loop(read, _move("load", "%v"))],
                 [_move("load", "%s"), _loop(read, _loop(_move("load", "%s")))],
                 [_loop(_write("%i"), _move("load", "%s", by_indices=True)), read]):
        assert not _get_unwaited(*body), _get_unwaited(*body)


def a_load_is_waited_before_its_tile_is_written():
    """Breaks if only what reads the tile counts: a fill, or another load, writes it with the load still to land on top,
    in this trip, in the next or on one way through a branch."""
    fill, load, read = _write("%s"), _move("load", "%s"), _read("%s")
    for body in ([load, fill, read],
                 [load, _move("load", "%v"), read],
                 [_loop(fill, load), read],
                 [_loop(fill, load, trips=None), read],
                 [load, _loop(_branch([fill], []), read, load)],
                 [load, _loop(_branch([fill, load], [])), read]):
        assert not _get_unwaited(*body), _get_unwaited(*body)


def two_gathers_by_one_tile_of_indices_are_in_flight_together():
    """Breaks if the record of the second gather's indices, which only reads them, waits for the first gather."""
    record = (f'"togsim.runtime_attribute.index"(%i) <{{capacity = array<i64: 8>, id = 0 : i32, operandSegmentSizes = '
              f'array<i32: 1, 0, 0, 0>, rank = 1 : i32}}> : ({_BUFFERS["%i"]}) -> ()')
    module = _place(_move("load", "%s", True), record, _move("load", "%t", True), _read("%s"), _read("%t"))
    ops = [o.name for o in ir_utils.walk(module.operation) if o.name.startswith(("pytorchsim.", "togsim."))]
    assert ops[:3] == [TransferOp.OPERATION_NAME, "togsim.runtime_attribute.index", TransferOp.OPERATION_NAME], ops


def pieces_of_a_tile_are_loaded_beside_one_another():
    """Breaks if the load of one piece of a tile is waited before another, which shares no element with it, starts, or
    not before one that does."""
    for rows, apart in (((4, 8), True), ((3, 8), False)):
        module = _place(_move("load", "%s", rows=(0, 4)), _move("load", "%s", rows=rows), _read("%s"))
        kinds = {TransferOp.OPERATION_NAME: "load", WaitOp.OPERATION_NAME: "wait"}
        steps = [kinds[op.name] for op in ir_utils.walk(module.operation) if op.name in kinds]
        assert (steps[:2] == ["load"] * 2) == apart and steps.count("wait") == 2, (rows, steps)


def _touch_columns(first, reads=False):
    """A write of four of %s's columns in every lane, or a read of them, from `first`, an affine expression, on."""
    op, value = ("load %s", "%u = ") if reads else ("store %w, %s", "")
    return f"{value}affine.vector_{op}[0, {first}] : memref<8x16xf32, 1>, vector<4xf32>"


def _move_columns(direction, first, count=4, tile="%s"):
    """A transfer of `count` of the tile's columns, from `first`, an affine expression of %l0, on."""
    return (f"%at = affine.apply affine_map<(d0) -> ({first.replace('%l0', 'd0')})>(%l0)\n"
            + _move(direction, tile, columns=("%at", count)))


def _get_steps(*body):
    """What the program does to its tiles, in program order, with its loops and what each wait takes."""
    names = {"affine.for": "loop", "affine.vector_store": "write", "affine.vector_load": "read", "test.use": "read",
             TransferOp.OPERATION_NAME: "move"}
    module = _place(*body)
    ops = [op for op in ir_utils.walk(module.operation) if op.name in (*names, WaitOp.OPERATION_NAME)]
    return [f"wait {_amount(op)}" if op.name == WaitOp.OPERATION_NAME else names[op.name] for op in ops]


def a_store_is_waited_before_a_write_of_the_bytes_it_sends_alone():
    """Breaks if a store of one part of a tile is waited before what writes another part, in a later trip or behind the
    loop, or not before what may write one byte of its part, in whatever later trip."""
    write, store = _touch_columns, functools.partial(_move_columns, "store")
    outside, inside = ["loop", "write", "move", "wait 96"], ["loop", "wait 32", "write", "move", "wait 32"]
    packed = "affine.vector_store %j, %k[0, %l0 * 2] : memref<1x8xi32, strided<[8, 1]>, 1>, vector<2xi32>"
    for body, steps in (([_loop(write("%l0 * 4"), store("%l0 * 4"))], outside),
                        ([_loop(write("8 - %l0 * 4"), store("8 - %l0 * 4"))], outside),
                        ([_loop(packed, store("%l0 * 4", tile="%h"))], outside),
                        ([_loop(write("%l0 * 4"), store("%l0 * 4", 5))],
                         ["loop", "wait 40", "write", "move", "wait 40"]),
                        ([_loop(write("(%l0 mod 2) * 8"), store("(%l0 mod 2) * 8"))], inside),
                        ([_loop(write("%n"), store("%l0 * 4"))], inside),
                        ([_loop(write("0"), store("0"), trips=1)], ["loop", "write", "move", "wait 32"]),
                        ([_loop(_loop(write("%l0 * 4"), store("%l0 * 4")))], ["loop", "wait 96", *outside]),
                        ([_loop(write("%l0 * 4"), store("%l0 * 4")), write("12")], outside[:3] + ["write", "wait 96"]),
                        ([_loop(write("%l0 * 4"), store("%l0 * 4")), write("11")], outside + ["write"])):
        assert _get_steps(*body) == steps, (body, _get_steps(*body), steps)


def a_load_is_waited_in_its_loop_before_a_read_of_the_bytes_it_fills_alone():
    """Breaks if a load of one part of a tile is waited at the end of its trip though the later ones read another part, or
    not there though one of them reads this part."""
    read, load = functools.partial(_touch_columns, reads=True), functools.partial(_move_columns, "load")
    for body, steps in (([_loop(read("12"), load("%l0 * 4")), _read("%s")],
                         ["loop", "read", "move", "wait 96", "read"]),
                        ([_loop(read("%l0 * 4"), load("%l0 * 4 + 4")), _read("%s")],
                         ["loop", "read", "move", "wait 32", "read"]),
                        ([_loop(read("8"), load("%l0 * 4")), _read("%s")],
                         ["loop", "read", "move", "wait 96", "read"]),
                        ([_loop(read("4"), load("%l0 * 4")), _read("%s")],
                         ["loop", "read", "move", "wait 32", "read"])):
        assert _get_steps(*body) == steps, (body, _get_steps(*body), steps)


def a_transfer_in_one_arm_of_a_branch_is_not_waited_in_the_other():
    """Breaks if the first op below a transfer that needs it, in program order, takes its wait when it stands in the
    other arm of a branch: that arm does not run after the transfer, and what does finds it in flight; so does a next
    trip of a loop, which may take either arm. Breaks too if a load is waited behind the branch: the other arm started
    none."""
    fill, store, load, read = _write("%s"), _move("store", "%s"), _move("load", "%s"), _read("%s")
    for body in ([fill, _branch([store], [fill]), fill, store],
                 [fill, _loop(_branch([store], [fill]))],
                 [_loop(_branch([fill, store], [fill]))],
                 [_loop(_branch([fill], [fill, store]))],
                 [_branch([_branch([store], [read])], [read]), fill],
                 [_loop(_branch([_branch([store], [])], [fill]))],
                 [_branch([load], [read]), read],
                 [load, _loop(_branch([load], [read]))],
                 [_branch([load], [_move("load", "%t"), _read("%t")]), read],
                 [_loop(_branch([_loop(load)], [])), read]):
        assert not _get_unwaited(*body), _get_unwaited(*body)


def a_transfer_the_condition_of_a_while_starts_is_waited_in_the_condition():
    """Breaks if its wait stands in the body, before what needs it there: the condition runs once more than the body, so
    the last of its transfers is in flight behind the loop."""
    fill, store, load, read = _write("%s"), _move("store", "%s"), _move("load", "%s"), _read("%s")
    for body in ([_while([load], [read]), read],
                 [_while([load], [fill]), read],
                 [_while([load], []), read],
                 [_while([fill, store], [fill])],
                 [_while([store], [fill]), fill],
                 [_loop(_while([load], [read]), read)],
                 [_while([read], [load]), read],
                 [_while([], [read, load]), read]):
        assert not _get_unwaited(*body), _get_unwaited(*body)


def nested_loops_wait_a_store_once_each():
    """Breaks if the loops around a store wait it at one place, twice: the second waits for what the first did."""
    module = _place(_loop(_loop(_write("%s"), _move("store", "%s"))))
    behind = [ir_utils.op_of(o).name for op in ir_utils.walk(module.operation) if op.name == WaitOp.OPERATION_NAME
              for o in [list(op.block.operations)[[ir_utils.op_of(x) for x in op.block.operations].index(op) + 1]]]
    assert sorted(behind) == ["affine.for", "func.return", "linalg.fill"], behind


CASES = [a_whole_transfer_takes_one_wait_before_the_loop_that_reads_it,
         a_tile_both_arms_of_a_branch_read_is_waited_before_the_branch,
         a_gather_waits_after_it_starts_not_where_its_indices_are_read,
         a_wait_that_leaves_out_a_buffer_of_its_transfer_is_refused,
         whole_loads_started_together_are_waited_before_the_first_of_them_is_read,
         a_tile_loaded_for_the_next_trip_is_waited_at_the_end_of_this_one,
         a_masked_load_is_sized_by_its_bounds_wherever_its_wait_is,
         a_load_needed_sooner_starts_before_those_no_smaller,
         loads_into_two_windows_of_a_buffer_are_waited_before_the_buffer_is_read,
         a_load_is_waited_before_one_into_a_window_that_may_hold_its_elements_starts,
         loads_into_windows_side_by_side_in_each_row_are_in_flight_together,
         a_window_a_loop_moves_along_the_rows_lies_beside_one_after_it,
         a_load_into_a_window_nothing_reads_is_waited_behind_its_loads,
         a_subtiled_transfer_takes_its_semaphore_and_one_wait_for_what_it_signals,
         a_subtiled_transfers_wait_lands_in_the_buffer_its_tile_views,
         a_looped_store_waits_before_the_next_trips_writer_and_once_more_before_the_return,
         a_store_no_writer_follows_waits_before_the_return,
         a_store_in_an_uncounted_loop_waits_at_the_end_of_each_trip,
         a_transfer_is_waited_before_what_it_reads_is_written_through_any_view,
         a_store_in_a_loop_is_waited_before_a_next_trip_of_any_loop_around_it_writes_its_buffer,
         a_load_is_waited_in_the_loop_whose_next_trip_reads_its_tile,
         a_load_is_waited_before_its_tile_is_written,
         two_gathers_by_one_tile_of_indices_are_in_flight_together,
         pieces_of_a_tile_are_loaded_beside_one_another,
         a_store_is_waited_before_a_write_of_the_bytes_it_sends_alone,
         a_load_is_waited_in_its_loop_before_a_read_of_the_bytes_it_fills_alone,
         a_transfer_in_one_arm_of_a_branch_is_not_waited_in_the_other,
         a_transfer_the_condition_of_a_while_starts_is_waited_in_the_condition,
         nested_loops_wait_a_store_once_each]


def main():
    from mlir.ir import Context, Location
    failed = 0
    for case in CASES:
        try:
            with Context() as ctx, Location.unknown():
                ctx.allow_unregistered_dialects = True
                case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
