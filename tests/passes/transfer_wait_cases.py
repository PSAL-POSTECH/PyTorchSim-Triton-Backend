"""Every transfer is async and takes one wait before its tile is first read, at its own loop depth: a
wait at a reader inside a loop the transfer is not in would cut that loop into one block a trip for the
TOG -- 4097 blocks for a 1x2048x2048 matrix-vector product.
    python3 tests/passes/transfer_wait_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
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
    memref.dealloc %s : memref<8x16xf32, 1>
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


def a_looped_store_waits_before_the_next_trips_writer_and_once_more_before_its_free():
    """Breaks if the store's last trip is still in flight when its buffer is freed (no tail wait),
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
    assert after[i + 1].name == "memref.dealloc", after[i + 1]
    assert _amount(tail[0]) == 4 * 16 == _amount(inner[0]), (_amount(tail[0]), _amount(inner[0]))
    store = [o for o in ops if o.name == TransferOp.OPERATION_NAME][0].opview
    assert list(tail[0].opview.in_flight_buffers) == [store.sram, store.dram]


def a_store_no_writer_follows_waits_before_its_buffers_free():
    """Breaks if an async store nothing writes after keeps no wait: its free would end the buffer
    with the transfer still reading it."""
    _m, ops, waits = _looped(("", ""))
    assert len(waits) == 1, waits
    after = list(waits[0].block.operations)
    assert after[after.index(waits[0]) + 1].name == "memref.dealloc"
    assert _amount(waits[0]) == 64


def a_store_in_an_uncounted_loop_waits_at_the_end_of_each_trip():
    """Breaks if pytorchsim-legalize-transfers states a tail wait whose batch is not a constant, or leaves a
    store in flight at its buffer's free: past a loop of no constant trip count each trip's store is waited at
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
    """Breaks if a gather's wait does not name its indices, or if verify_wait_buffers takes a wait that leaves them
    out: their buffer could be written with the gather still reading it."""
    from mlir.ir import Module, Operation
    module = Module.parse(_GATHER)
    _KEPT.append(module)
    place_waits.run(module)
    place_waits.verify_wait_buffers(module)
    ops = list(ir_utils.walk(module.operation))
    gather = [o for o in ops if o.name == TransferOp.OPERATION_NAME][1].opview
    wait = [o for o in ops if o.name == WaitOp.OPERATION_NAME][1]
    assert list(wait.opview.in_flight_buffers) == [gather.sram, gather.dram, gather.gather_indices], wait
    from mlir.ir import InsertionPoint
    Operation.create(wait.name, operands=list(wait.operands)[:4], ip=InsertionPoint(wait), loc=wait.location)
    wait.erase()
    try:
        place_waits.verify_wait_buffers(module)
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


_WINDOWS = """
module {
  memref.global "private" @a : memref<8x32xf32, 1>
  func.func @f(%x: memref<65536xf32>, %n: index) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0.0 : f32
    %a = memref.get_global @a : memref<8x32xf32, 1>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
      %p = memref.reinterpret_cast %a to offset: [0], sizes: [8, 16], strides: [32, 1]
          : memref<8x32xf32, 1> to memref<8x16xf32, strided<[32, 1]>, 1>
      %q = memref.reinterpret_cast %a to offset: [16], sizes: [8, 16], strides: [32, 1]
          : memref<8x32xf32, 1> to memref<8x16xf32, strided<[32, 1], offset: 16>, 1>
      "pytorchsim.transfer"(%x, %c0, %p, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64,
          dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
          : (memref<65536xf32>, index, memref<8x16xf32, strided<[32, 1]>, 1>, index, index) -> ()
      "pytorchsim.transfer"(%x, %c0, %q, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64,
          dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
          : (memref<65536xf32>, index, memref<8x16xf32, strided<[32, 1], offset: 16>, 1>, index, index) -> ()
      %READ
      scf.yield %s : f32
    }
    return %r : f32
  }
}
"""


def _windows(read):
    from mlir.ir import Module
    module = Module.parse(_WINDOWS.replace("%READ", read))
    _KEPT.append(module)
    place_waits.run(module)
    assert module.operation.verify()
    loop = [o for o in ir_utils.walk(module.operation) if o.name == "scf.for"][0]
    kinds = (TransferOp.OPERATION_NAME, WaitOp.OPERATION_NAME, "memref.load")
    return [o.operation.name for o in loop.regions[0].blocks[0].operations if o.operation.name in kinds]


def loads_into_two_windows_of_a_buffer_are_waited_before_the_buffer_is_read():
    """Breaks if a load into a window of a buffer (memref.reinterpret_cast) takes no wait, or one past the read: what
    reads the buffer itself is a reader of each window."""
    got = _windows("%u = memref.load %a[%c0, %c0] : memref<8x32xf32, 1>\n      %s = arith.addf %acc, %u : f32")
    assert got == [TransferOp.OPERATION_NAME] * 2 + [WaitOp.OPERATION_NAME] * 2 + ["memref.load"], got


def a_load_into_a_window_nothing_reads_is_waited_behind_its_loads():
    """Breaks (KeyError) if the next trip's first use of a window is looked up by the window, not by its buffer, or if
    loads nothing reads are left in flight at the trip's end."""
    got = _windows("%s = arith.addf %acc, %acc : f32")
    assert got == [TransferOp.OPERATION_NAME] * 2 + [WaitOp.OPERATION_NAME] * 2, got


_UNREAD = """
module {
  memref.global @out : memref<8x16xf32, 1>
  func.func @f(%x: memref<65536xf32>) {
    %c0 = arith.constant 0 : index
    %s = memref.get_global @out : memref<8x16xf32, 1>
    affine.for %i = 0 to 3 {
      "pytorchsim.transfer"(%x, %c0, %s, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>,
          dram_arg = 0 : i64,
          dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}>
          : (memref<65536xf32>, index, memref<8x16xf32, 1>, index, index) -> ()
    }
    return
  }
}
"""


def a_load_nothing_here_reads_is_waited_at_the_functions_end():
    """Breaks if a kernel that only loads its scratchpad output ends with the load in flight, or waits for fewer
    trips than it started."""
    from mlir.ir import Module
    module = Module.parse(_UNREAD)
    _KEPT.append(module)
    place_waits.run(module)
    assert module.operation.verify()
    waits = [o for o in ir_utils.walk(module.operation) if o.name == WaitOp.OPERATION_NAME]
    assert len(waits) == 1 and _amount(waits[0]) == 3 * 8 * 16, waits
    after = [o.operation for o in waits[0].block.operations]
    assert after[after.index(waits[0]) + 1].name == "func.return", after


CASES = [a_whole_transfer_takes_one_wait_before_the_loop_that_reads_it,
         a_load_nothing_here_reads_is_waited_at_the_functions_end,
         a_tile_both_arms_of_a_branch_read_is_waited_before_the_branch,
         a_gather_waits_after_it_starts_not_where_its_indices_are_read,
         a_wait_that_leaves_out_a_buffer_of_its_transfer_is_refused,
         whole_loads_started_together_are_waited_before_the_first_of_them_is_read,
         a_tile_loaded_for_the_next_trip_is_waited_at_the_end_of_this_one,
         loads_into_two_windows_of_a_buffer_are_waited_before_the_buffer_is_read,
         a_load_into_a_window_nothing_reads_is_waited_behind_its_loads,
         a_subtiled_transfer_takes_its_semaphore_and_one_wait_for_what_it_signals,
         a_subtiled_transfers_wait_lands_in_the_buffer_its_tile_views,
         a_looped_store_waits_before_the_next_trips_writer_and_once_more_before_its_free,
         a_store_no_writer_follows_waits_before_its_buffers_free,
         a_store_in_an_uncounted_loop_waits_at_the_end_of_each_trip]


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
