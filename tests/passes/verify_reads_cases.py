"""The TOG reads a buffer only once it is filled (pipeline/tog/verify_reads.py): a buffer a load fills is read
after a wait on that load's semaphore on every path, and no op reads a buffer nothing fills.
    python3 tests/passes/verify_reads_cases.py        exit 0 iff every case holds"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline.tog import verify_reads  # noqa: E402

LOAD = """"togsim.dma"(%c0, {sem}{extent}) {{dir = 0 : i32, arg_id = 0 : i32, dims = array<i64: 64>,
          strides = array<i64: 1>, elem = "f32", is_async = true, read_bufs = array<i64>,
          write_bufs = array<i64: {buf}>, indirect = 0 : i32{dyn}}} : ({types}) -> ()"""
WAIT = '"togsim.memory_barrier"({sem}) : (index) -> ()'
READ = """"togsim.compute"() {{tile_id = 0 : i64, compute_type = 0 : i32, read_bufs = array<i64: {bufs}>,
          write_bufs = array<i64: 2>}} : () -> ()"""
KERNEL = """
module attributes {{"ttg.threads-per-warp" = 128 : i32}} {{
  func.func @kernel(%x: memref<*xf32>{held}, %taken: i1) {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %s0 = arith.constant 0 : index
    %s1 = arith.constant 1 : index
    {body}
    return
  }}
}}
"""
LABELS = ["spad0", "spad1", "spad2", "scratchpad_argument0"]
HELD = """ {pytorchsim.memory = "scratchpad", pytorchsim.sizes = array<i64: 64>, pytorchsim.strides = array<i64: 1>, pytorchsim.lane_dimension = array<i64: 64, 1, 1, 1>, pytorchsim.assigned = false}"""


def _load(sem, buf, extent=None):
    if extent is None:
        return LOAD.format(sem=sem, buf=buf, extent="", dyn="", types="index, index")
    return LOAD.format(sem=sem, buf=buf, extent=", " + extent, dyn=", dyn_dims = array<i64: 0>",
                       types="index, index, index")


def _refusal(body, held=""):
    """What verify_reads refuses the kernel of `body` with, or None."""
    from mlir.ir import Module
    module = Module.parse(KERNEL.format(body=body, held=held))
    assert module.operation.verify()
    kernel = list(module.body.operations)[0]
    try:
        verify_reads.run(module, SimpleNamespace(block=kernel.regions[0].blocks[0],
                                                 bufs=SimpleNamespace(labels=lambda: LABELS)))
    except RuntimeError as e:
        return str(e)
    return None


def loads_of_a_loop_waited_once_after_it_are_read_and_a_read_ahead_of_that_wait_is_refused():
    """Breaks if a wait that covers every trip's loads is not taken for them, or a read standing before it
    passes."""
    loop = "scf.for %i = %c0 to %c4 step %c1 {\n" + _load("%s0", 0) + "\n" + _load("%s1", 1) + "\n" \
        + WAIT.format(sem="%s1") + "\n}\n"
    assert _refusal(loop + WAIT.format(sem="%s0") + "\n" + READ.format(bufs="0, 1")) is None
    why = _refusal(loop + READ.format(bufs="0, 1") + "\n" + WAIT.format(sem="%s0"))
    assert why and "spad0" in why and "semaphore 0" in why, why


def a_wait_in_one_arm_of_a_branch_does_not_cover_the_read_after_it():
    """Breaks if the analysis follows one path: the arm not taken leaves the load unwaited."""
    one = "scf.if %taken {\n" + WAIT.format(sem="%s0") + "\n}\n"
    both = "scf.if %taken {\n" + WAIT.format(sem="%s0") + "\n} else {\n" + WAIT.format(sem="%s0") + "\n}\n"
    why = _refusal(_load("%s0", 0) + "\n" + one + READ.format(bufs="0"))
    assert why and "spad0" in why, why
    assert _refusal(_load("%s0", 0) + "\n" + both + READ.format(bufs="0")) is None


def a_read_each_trip_of_a_buffer_reloaded_for_the_next_is_refused():
    """Breaks if a loop's body is judged from its first trip alone: the second reads what the first's load,
    waited only after the loop, is still filling."""
    body = _load("%s0", 0) + "\n" + WAIT.format(sem="%s0") + "\nscf.for %i = %c0 to %c4 step %c1 {\n" \
        + READ.format(bufs="0") + "\n" + _load("%s0", 0) + "\n}\n" + WAIT.format(sem="%s0")
    why = _refusal(body)
    assert why and "spad0" in why, why


def a_wait_in_a_loop_covers_the_read_after_it_only_where_the_loop_is_known_to_run():
    """Breaks if a loop of a constant trip or more counts as one that may be skipped, or one of no known trips, or of
    none, as one that runs."""
    loop = "scf.for %i = %c0 to {n} step %c1 {{\n" + WAIT.format(sem="%s0") + "\n}}\n"
    read = lambda n: _refusal("%n = arith.index_cast %taken : i1 to index\n" + _load("%s0", 0) + "\n"
                              + loop.format(n=n) + READ.format(bufs="0"))
    assert read("%c1") is None and read("%c4") is None
    for n in ("%c0", "%n"):
        why = read(n)
        assert why and "spad0" in why, why


def a_fill_chunk_no_wait_covers_leaves_its_buffer_readable():
    """Breaks if a load whose sized dim is the constant 0 counts as in flight: togsim-lower-waits lowers no
    wait on a semaphore only fill chunks signal, and the DMA never runs."""
    assert _refusal(_load("%s0", 0, extent="%c0") + "\n" + READ.format(bufs="0")) is None
    why = _refusal(_load("%s0", 0, extent="%c4") + "\n" + READ.format(bufs="0"))
    assert why and "spad0" in why, why


def a_buffer_nothing_fills_is_read_only_when_the_graph_fills_it():
    """Breaks if a read of a buffer no load or compute fills passes, or a scratchpad argument's slot is not taken
    for one."""
    why = _refusal(READ.format(bufs="3"))
    assert why and "scratchpad_argument0" in why and "fills" in why, why
    assert _refusal(READ.format(bufs="3"), held=HELD) is None


def a_buffer_a_loop_hands_on_is_read_once_its_own_load_is_waited():
    """Breaks if the buffers of a rotating buffer are taken for one, whose next load is always in flight, if a trip may
    read the one a later trip waits for, or if %n, which starts at %now's constant, counts as a semaphore."""
    now, following = (_load("%s0", 0) + """
      %r:3 = scf.for %i = %c0 to %c4 step %c1 iter_args(%now = %s0, %next = %s1, %n = %c0) -> (index, index, index) {
      """ + _load("%next", 3) + "\n" + WAIT.format(sem="%now") + "\n" + READ.format(bufs=read) + """
        scf.yield %next, %now, %i : index, index, index
      } {carried_bufs = [0, 2, 3, 0, 1, 3, 2, 1]}""" for read in (2, 3))
    assert _refusal(now) is None
    why = _refusal(following)
    assert why and LABELS[3] in why, why


CASES = [loads_of_a_loop_waited_once_after_it_are_read_and_a_read_ahead_of_that_wait_is_refused,
         a_wait_in_one_arm_of_a_branch_does_not_cover_the_read_after_it,
         a_read_each_trip_of_a_buffer_reloaded_for_the_next_is_refused,
         a_wait_in_a_loop_covers_the_read_after_it_only_where_the_loop_is_known_to_run,
         a_fill_chunk_no_wait_covers_leaves_its_buffer_readable,
         a_buffer_nothing_fills_is_read_only_when_the_graph_fills_it,
         a_buffer_a_loop_hands_on_is_read_once_its_own_load_is_waited]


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
