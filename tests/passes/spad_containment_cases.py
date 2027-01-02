"""pytorchsim-verify-scratchpad-containment: an access past its own buffer's slot (need_per_lane, one
lane's share) is refused whatever sits beside it; one whose range is not static is counted unknown.
    python3 tests/passes/spad_containment_cases.py        exit 0 iff every case holds"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline.codegen import codegen  # noqa: E402
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.contract.stage_error import StageError  # noqa: E402
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.codegen import lower_file  # noqa: E402

pytorchsim.register()
T = machine.subtarget()


def _ctx():
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    return ctx


def _func(args, body, allocs, extra=""):
    decl = "\n".join(f"    %{n} = memref.alloc() : {t}" for n, t in allocs)
    return (f"module {{\n{extra}  func.func @f({args}) {{\n    %c0 = arith.constant 0 : index\n"
            f"    %c1 = arith.constant 1 : index\n{decl}\n{body}\n    return\n  }}\n}}")


def _lowered(text, **kw):
    """`text` through TO_LLVM; the refusal's message, or None when it lowered."""
    from pytorchsim_triton_compiler.pipeline.common import verify_scratchpad_containment as chk
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "in.mlir"), os.path.join(d, "out.mlir")
        with open(src, "w") as f:
            f.write(text)
        try:
            lower_file(src, out, subtarget=T, **kw)
        except StageError as e:
            assert isinstance(e.__cause__, chk.ScratchpadOverrun), e
            return str(e)
    return None


def _audit(text):
    from pytorchsim_triton_compiler.pipeline.common import verify_scratchpad_containment as chk
    with _ctx(), ir.Location.unknown():
        m = ir.Module.parse(text)
        assert m.operation.verify()
        a = chk.audit(m, T.vector_lanes)
        return a.checked, len(a.unknown), [(w, lo, hi, s) for _, w, lo, hi, s in a.outside]


_TILE = "memref<32x16xf32, 1>"


def a_vector_past_its_lanes_share_is_refused_whatever_follows_it():
    """32 lanes of 16: a lane's slot is 64 bytes. A vector<32> from its start writes 128, into whichever
    buffer .spad puts next -- refused with that neighbour first, last, or absent alike."""
    store = f"    vector.store %v, %a[%c0, %c0] : {_TILE}, vector<32xf32>"
    for allocs in ([("a", _TILE), ("b", _TILE)], [("b", _TILE), ("a", _TILE)], [("a", _TILE)]):
        got = _lowered(_func("%v: vector<32xf32>", store, allocs))
        assert got is not None and "[0, 128)" in got and "slot of 64" in got, (allocs, got)


def a_strided_access_past_its_slot_is_refused_before_the_tpu_layer_lowers_it():
    """The tpu layer runs the check just before its strided passes; lowered, the access is no range the check reads,
    and the togsim.access record they leave is none to bound."""
    from pytorchsim_triton_compiler.pipeline.common import verify_scratchpad_containment as chk
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_strided_load, lower_strided_store
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu.compiler import TpuTarget
    order = TpuTarget.PASSES
    assert order.index(chk) + 1 == order.index(lower_strided_load) == order.index(lower_strided_store) - 1, order
    load = (f'    %v = "pytorchsim.strided_load"(%a, %c0, %c0) <{{count = 32 : i64, stride = 16 : i64}}> : '
            f"({_TILE}, index, index) -> vector<32xf32>")
    text = _func("", load, [("a", _TILE)])
    assert _audit(text)[2], _audit(text)
    with _ctx(), ir.Location.unknown():
        m = ir.Module.parse(text)
        lower_strided_load.run(m)
        assert "togsim.access" in str(m) and "pytorchsim.strided" not in str(m)
        assert not chk.audit(m, T.vector_lanes).outside


def a_cut_of_a_checked_kernel_is_lowered_unchecked():
    """Breaks if the cycle binary's lower (checked=False) runs the check its
    kernel's own lower already ran: the same overrun lowers there."""
    store = f"    vector.store %v, %a[%c0, %c0] : {_TILE}, vector<32xf32>"
    assert _lowered(_func("%v: vector<32xf32>", store, [("a", _TILE)]), checked=False) is None


def a_vector_inside_its_lanes_share_lowers():
    store = f"    vector.store %v, %a[%c0, %c0] : {_TILE}, vector<16xf32>"
    assert _lowered(_func("%v: vector<16xf32>", store, [("a", _TILE), ("b", _TILE)])) is None


def a_one_element_buffer_holds_a_vector_of_one_and_not_two():
    """The slot is the need, with no MIN_VEC slack: a vector<1> store to a one-element buffer is
    inside it, a vector<2> reaches one element past it."""
    one = "memref<1xf32, 1>"
    st = f"    vector.store %v, %a[%c0] : {one}, vector<1xf32>"
    assert _lowered(_func("%v: vector<1xf32>", st, [("a", one)])) is None
    two = f"    vector.store %v, %a[%c0] : {one}, vector<2xf32>"
    got = _lowered(_func("%v: vector<2xf32>", two, [("a", one)]))
    assert got is not None and "slot of 4" in got, got


def a_loop_counter_puts_the_access_where_its_last_trip_reaches():
    """256 rows on 128 lanes: two rows of 16 a lane. Two trips stay inside; a third is the next slot."""
    deep = "memref<256x16xf32, 1>"
    for trips, inside in ((2, True), (3, False)):
        body = (f"    %n = arith.constant {trips} : index\n"
                f"    scf.for %i = %c0 to %n step %c1 {{\n"
                f"      vector.store %v, %a[%i, %c0] : {deep}, vector<16xf32>\n    }}")
        checked, unknown, outside = _audit(_func("%v: vector<16xf32>", body, [("a", deep)]))
        assert (not outside) == inside and checked + len(outside) == 1, (trips, outside)


def an_index_known_only_at_run_time_is_unknown_never_refused():
    body = f"    vector.store %v, %a[%c0, %i] : {_TILE}, vector<16xf32>"
    text = _func("%v: vector<16xf32>, %i: index", body, [("a", _TILE)])
    assert _audit(text) == (0, 1, []), _audit(text)
    assert _lowered(text) is None


def a_bank_view_describing_bytes_past_the_slot_is_refused_before_anything_reads_it():
    def view(o):
        return (f'    %w = "pytorchsim.bank_view"(%a) : ({_TILE}) -> '
                f'memref<1x16xf32, strided<[16, 1], offset: {o}>, 1>')
    assert _audit(_func("", view(0), [("a", _TILE)]))[2] == []
    got = _audit(_func("", view(8), [("a", _TILE)]))[2]
    assert got == [("view", 32, 96, 64)], got


def a_transfers_footprint_is_the_dmas_own_walk_of_its_descriptor():
    """256 rows on 128 lanes, MVIN'd at element `at` of a lane's bank: the DMA walks two laps of 16
    from there. At 0 it fills the slot; at 16 its second lap is the next buffer's."""
    deep = "memref<256x16xf32, 1>"
    tx = ('    %at = arith.constant {at} : index\n'
          '    "pytorchsim.transfer"(%d, %c0, %a, %at, %c0) <{{direction = #pytorchsim<direction load>, '
          'dram_arg = 0 : i64, '
          'dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}}> : '
          f'(memref<4096xf32>, index, {deep}, index, index) -> ()')
    assert _audit(_func("%d: memref<4096xf32>", tx.format(at=0), [("a", deep)])) == (1, 0, [])
    got = _audit(_func("%d: memref<4096xf32>", tx.format(at=16), [("a", deep)]))[2]
    assert got == [("transfer", 64, 192, 128)], got


def a_gathers_span_holds_its_indices_only_where_they_lie_in_its_tiles_buffer():
    """Breaks if the bytes an op touches of a buffer leave out one of its accesses there, or take in one elsewhere."""
    from pytorchsim_triton_compiler.pipeline.common.verify_scratchpad_containment import Ranges, get_span
    from pytorchsim_triton_compiler.support.ir_utils import funcs, walk
    window = "memref<8xi64, strided<[16]>, 1>"
    later = "memref<8xi64, strided<[16], offset: 3>, 1>"
    allocs = [("t", "memref<8x16xi64, 1>"), ("i", "memref<8xi64, 1>")]
    for indices, ty, spans in (("%i", "memref<8xi64, 1>", [(64, 96), (0, 8)]), ("%w", window, [(0, 96), None]),
                               ("%l", later, [(24, 96), None])):
        body = (f"    %c8 = arith.constant 8 : index\n    %w = memref.reinterpret_cast %t to offset: [0], sizes: [8], "
                f"strides: [16] : memref<8x16xi64, 1> to {window}\n"
                f"    %l = memref.reinterpret_cast %t to offset: [3], sizes: [8], "
                f"strides: [16] : memref<8x16xi64, 1> to {later}\n"
                f'    "pytorchsim.transfer"(%x, %c0, %t, %c8, %c0, {indices}) <{{async = true, direction = '
                f"#pytorchsim<direction load>, dram_arg = 0 : i64, dram_strides = [0, 1], gather_dim = 0 : i64, "
                f"offset_stride = 16 : i64, chunk_sizes = [8, 4], "
                f"operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 0, 0, 0, 0>}}> : "
                f"(memref<65536xi64>, index, memref<8x16xi64, 1>, index, index, {ty}) -> ()")
        with _ctx(), ir.Location.unknown():
            module = ir.Module.parse(_func("%x: memref<65536xi64>", body, allocs))
            func = funcs(module)[0]
            buffers = [op.results[0] for op in walk(func) if op.name == "memref.alloc"]
            gather = next(op for op in walk(func) if op.name == pytorchsim.TransferOp.OPERATION_NAME)
            got = [get_span(gather, b, Ranges(func), T.vector_lanes) for b in buffers]
            assert got == spans, (indices, got, spans)


def an_op_that_states_nothing_or_lets_the_address_go_is_unknown_never_dropped():
    """A call, an unregistered op (no MemoryEffectOpInterface), and a pointer taken out of the buffer
    (Pure, no effect on it, no view) each reach the buffer in a way no index states: counted unknown.
    Before, effects_on's "unknown" and an empty effect set fell out of both counts: (0, 0, [])."""
    one = "memref<1x16xf32, 1>"
    call = _func("", f"    func.call @ext(%a) : ({_TILE}) -> ()", [("a", _TILE)],
                 extra=f"  func.func private @ext({_TILE})\n")
    poke = _func("%v: vector<32xf32>", f'    "test.poke"(%v, %a, %c0, %c0) : (vector<32xf32>, '
                 f'{_TILE}, index, index) -> ()', [("a", _TILE)])
    leak = _func("%x: f32", f"""    %p = memref.extract_aligned_pointer_as_index %a : {one} -> index
    %i = arith.index_cast %p : index to i64
    %c400 = arith.constant 400 : i64
    %q = arith.addi %i, %c400 : i64
    %ptr = llvm.inttoptr %q : i64 to !llvm.ptr
    llvm.store %x, %ptr : f32, !llvm.ptr""", [("a", one)])
    for text in (call, poke, leak):
        assert _audit(text) == (0, 1, []), (_audit(text), text)
    assert _lowered(call) is None and _lowered(leak) is None


def a_masked_access_moves_what_its_mask_says_so_it_is_unknown_not_refused():
    """vector<32> on a 64-byte slot with 16 of 32 lanes on reaches 64 bytes, inside: refusing it as if
    every lane were on (the reviewer's maskedstore_legal_mask, transfer_explicit_mask_legal) is wrong.
    Which lanes are on is the mask's run-time value: unknown. An all-true constant mask is no mask."""
    mask = "    %c16 = arith.constant 16 : index\n    %m = vector.create_mask %c16 : vector<32xi1>\n"
    ones = "    %m = arith.constant dense<true> : vector<32xi1>\n"
    store = f"    vector.maskedstore %a[%c0, %c0], %m, %v : {_TILE}, vector<32xi1>, vector<32xf32>"
    write = f"    vector.transfer_write %v, %a[%c0, %c0], %m {{in_bounds = [true]}} : vector<32xf32>, {_TILE}"
    for body in (store, write):
        text = _func("%v: vector<32xf32>", mask + body, [("a", _TILE)])
        assert _audit(text) == (0, 1, []), (_audit(text), body)
        assert _lowered(text) is None, body
        got = _audit(_func("%v: vector<32xf32>", ones + body, [("a", _TILE)]))[2]
        assert [w[1:] for w in got] == [(0, 128, 64)], (got, body)


def the_footprint_walks_the_descriptor_the_encoder_packs():
    """sram_footprints and _build_direct take a transfer's descriptor and sram indices from one helper,
    descriptor.direct: a change there reaches the packed slots and the footprint alike. Before, the
    footprint re-spelled _four_dims' arguments and the address beside the encoder's."""
    from pytorchsim_triton_compiler.support import descriptor as D
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_dma as L
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_transfer
    from pytorchsim_triton_compiler.pipeline.common import verify_scratchpad_containment as chk
    deep = "memref<256x16xf32, 1>"
    text = _func("%d: memref<4096xf32>",
                 '    "pytorchsim.transfer"(%d, %c0, %a, %c0, '
                 '%c0) <{direction = #pytorchsim<direction load>, dram_arg = 0 : '
                 'i64, dram_strides = [16, 1], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, '
                 f'0, 0>}}> : (memref<4096xf32>, index, {deep}, index, index) -> ()', [("a", deep)])
    direct, pack = D.direct, L._pack_desc
    packed, seen = [], []

    def wide(tx):
        d4, sidx = direct(tx)
        return d4._replace(spad=[2 * x for x in d4.spad]), sidx

    def record(shape4, dram4, scratchpad4, *a, **k):
        packed.append(list(scratchpad4))
        return pack(shape4, dram4, scratchpad4, *a, **k)
    try:
        L._pack_desc = record
        for use in (direct, wide):
            D.direct = L.direct = use
            with _ctx(), ir.Location.unknown():
                m = ir.Module.parse(text)
                seen.append([w[1:] for w in chk.audit(m, T.vector_lanes).outside])
                lower_transfer.run(m, vectorlane=T.vector_lanes, subtarget=T)
    finally:
        D.direct = L.direct = direct
        L._pack_desc = pack
    assert packed[1] == [2 * x for x in packed[0]] and packed[0] != packed[1], packed
    assert seen[0] == [] and seen[1] and seen[1][0][3] == 128 < seen[1][0][2], seen


def the_counts_reach_the_stage_log():
    """lower.run hands to_llvm its ctx.log: the checked and unknown counts are kept with the run,
    not dropped by run(). Before, to_llvm took no log and the unknowns were invisible."""
    known = f"    vector.store %v, %a[%c0, %c0] : {_TILE}, vector<16xf32>\n"
    late = f"    vector.store %v, %a[%c0, %i] : {_TILE}, vector<16xf32>"
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "in.mlir"), os.path.join(d, "out.mlir")
        with open(src, "w") as f:
            f.write(_func("%v: vector<16xf32>, %i: index", known + late, [("a", _TILE)]))
        lines = []
        lower_file(src, out, subtarget=T, log=lines.append)
    said = [x for x in lines if "verify-scratchpad-containment" in x]
    assert said == ["[target-specific] pytorchsim-verify-scratchpad-containment: 1 access(es) inside their "
                    "slot, 1 unknown, 0 outside"], lines


def the_check_runs_in_to_llvm_after_the_last_access_is_made_and_before_buffers_are_placed():
    """It is materialize-scratchpad-buffers' precondition; that pass follows the last one that makes an access."""
    from pytorchsim_triton_compiler.pipeline.common import materialize_scratchpad_buffers
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_runtime_attributes
    from pytorchsim_triton_compiler.pipeline.common import verify_scratchpad_containment
    assert verify_scratchpad_containment not in codegen().PASSES, codegen().PASSES
    assert (codegen().PASSES.index(lower_runtime_attributes)
            < codegen().PASSES.index(materialize_scratchpad_buffers))


CASES = [a_vector_past_its_lanes_share_is_refused_whatever_follows_it,
         a_strided_access_past_its_slot_is_refused_before_the_tpu_layer_lowers_it,
         a_cut_of_a_checked_kernel_is_lowered_unchecked,
         a_vector_inside_its_lanes_share_lowers,
         a_one_element_buffer_holds_a_vector_of_one_and_not_two,
         a_loop_counter_puts_the_access_where_its_last_trip_reaches,
         an_index_known_only_at_run_time_is_unknown_never_refused,
         a_bank_view_describing_bytes_past_the_slot_is_refused_before_anything_reads_it,
         a_transfers_footprint_is_the_dmas_own_walk_of_its_descriptor,
         a_gathers_span_holds_its_indices_only_where_they_lie_in_its_tiles_buffer,
         an_op_that_states_nothing_or_lets_the_address_go_is_unknown_never_dropped,
         a_masked_access_moves_what_its_mask_says_so_it_is_unknown_not_refused,
         the_footprint_walks_the_descriptor_the_encoder_packs,
         the_counts_reach_the_stage_log,
         the_check_runs_in_to_llvm_after_the_last_access_is_made_and_before_buffers_are_placed]


def main():
    bad = 0
    for case in CASES:
        try:
            case()
            print(f"ok    {case.__name__}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
