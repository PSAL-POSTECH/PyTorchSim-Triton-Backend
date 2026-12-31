"""lower_convert_layout emits a permute's rows as the unit takes them: its bank
reads and writes are in bounds, read off the IR right after the pass.
    python3 tests/passes/xlu_permute_emission_cases.py   exit 0 iff all hold"""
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

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_convert_layout  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.pytorchsim_tpu import (  # noqa: E402
    MiscLaneIdxOp, XluPopOp, XluPushOp, XluSetPatternOp)
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

SPLIT = os.path.join(ROOT, "tests", "cases", "mechanism", "ptr", "ptr_div_only_axis_split.py")
CUMSUM = os.path.join(ROOT, "tests", "cases", "mechanism", "ops", "ops_cumsum_bool_promoted.py")
PERMUTE_I64 = os.path.join(ROOT, "tests", "cases", "mechanism", "ops", "ops_xlu_permute_i64.py")
TRANSFERS = ("vector.transfer_read", "vector.transfer_write")
_DUMPS = {}


def _after_cross_lane(kernel):
    """The text of the IR right after the cross-lane move pass, compiled once per kernel on a machine whose loads
    take a chunk's cycles (suite_target.priced_machine), so a copy is a move where it costs less."""
    if kernel not in _DUMPS:
        with tempfile.TemporaryDirectory() as d:
            w = os.path.join(d, "w")
            subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"), kernel,
                            "--workdir", w, "--to", "target-specific"], check=False, capture_output=True,
                           env=dict(os.environ, PYTORCHSIM_COMPILE_TARGET=suite_target.priced_machine(d)))
            out = [f for f in sorted(os.listdir(os.path.join(w, "passes/3-target-specific")))
                   if f.endswith("-tpu-lower-convert-layout.mlir")]
            _DUMPS[kernel] = open(os.path.join(w, "passes/3-target-specific", out[0])).read()
    return _DUMPS[kernel]


def _is_push(o):
    return o.name == XluPushOp.OPERATION_NAME


def _is_set(o):
    return o.name == XluSetPatternOp.OPERATION_NAME


def _is_pop(o):
    return o.name == XluPopOp.OPERATION_NAME


def _unit_blocks(m):
    """Each op that directly holds an XLU push or pop: (the ops beside them, whether it pops)."""
    held = []
    for o in walk(m.operation):
        if _is_push(o) or _is_pop(o):
            p = o.parent
            for i, (q, ops, pops) in enumerate(held):
                if q == p:
                    held[i] = (q, ops, pops or _is_pop(o))
                    break
            else:
                held.append((p, [x for r in p.regions for b in r.blocks for x in b.operations],
                             _is_pop(o)))
    return [(ops, pops) for _, ops, pops in held]


def _in_bounds(o):
    return [ir.BoolAttr(x).value for x in ir.ArrayAttr(o.attributes["in_bounds"])]


def _masked(o):
    return list(ir.DenseI32ArrayAttr(o.attributes["operandSegmentSizes"]))[-1] > 0


def _store_of(pop):
    """The transfer_write a pop's value reaches, and the names of the ops that feed that store."""
    todo, seen = [pop], []
    while todo:
        o = todo.pop()
        for r in o.results:
            for u in r.uses:
                x = u.owner
                if x.name == TRANSFERS[1]:
                    return x, _feeders(x)
                if not any(x == y for y in seen):
                    seen.append(x)
                    todo.append(x)
    return None, []


def _feeders(store):
    """The names of the ops the stored value is computed from, back to the pop."""
    names, todo = [], [store.operands[0]]
    while todo:
        v = todo.pop()
        if isinstance(v, ir.BlockArgument):
            continue
        o = v.owner
        names.append(o.name)
        if not _is_pop(o):
            todo.extend(o.operands)
    return names


def _pop_stores(kernel):
    """Per pop: (whether its store is masked, the names of the ops feeding the store)."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(_after_cross_lane(kernel))
        got = []
        for o in walk(m.operation):
            if _is_pop(o):
                store, names = _store_of(o)
                got.append((store is not None and _masked(store), names))
        return got


def every_permute_transfer_is_in_bounds():
    """The rounds' rows are checked inside the banks before any is emitted, so no transfer of a
    push or a pop carries bounds check. Breaks if the permute drops `in_bounds`."""
    for kernel in (SPLIT, CUMSUM):
        with ir.Context() as ctx, ir.Location.unknown():
            ctx.allow_unregistered_dialects = True
            m = ir.Module.parse(_after_cross_lane(kernel))
            got = [_in_bounds(o) for ops, _ in _unit_blocks(m) for o in ops if o.name in TRANSFERS]
            assert got and all(all(b) for b in got), (os.path.basename(kernel), got)


def a_partial_round_stores_under_its_mask_and_reads_nothing():
    """ptr_div_only_axis_split's round writes only some lanes of each row: its pop's store is masked
    to them, with no read of the row and no select. Breaks if a partial pop read-modify-writes."""
    pops = _pop_stores(SPLIT)
    assert any(masked for masked, _ in pops), pops
    for masked, names in pops:
        assert masked, names
        assert TRANSFERS[0] not in names and "arith.select" not in names, names


def an_i64_partial_round_joins_its_high_word_under_the_mask():
    """An i64 pop's high word joins the low word already in the row, so it reads the row, and its
    store is masked to the round's lanes too. Breaks if the join's store writes every lane."""
    pops = _pop_stores(PERMUTE_I64)
    assert all("arith.select" not in names for _, names in pops), pops
    low = sum(1 for masked, names in pops if masked and TRANSFERS[0] not in names)
    high = sum(1 for masked, names in pops if masked and TRANSFERS[0] in names)
    assert low and high == low, (low, high)


def a_partial_round_moves_a_register_of_rows():
    """ptr_div_only_axis_split's partial round runs its rows of f32 on at step 1 and writes some lanes of a row, so a
    push and a pop carry a register of them, and the store's mask, from i64 lane numbers a register holds half as many
    of, covers them all. Breaks if the lane numbers bound the push."""
    from pytorchsim_triton_compiler.contract import machine
    per_reg = machine.VLEN_BITS // 32
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(_after_cross_lane(SPLIT))
        widths = {(o.name, ir.VectorType(o.results[0].type if _is_pop(o) else o.operands[0].type)
                   .shape[0]) for o in walk(m.operation) if _is_push(o) or _is_pop(o)}
        masks = {ir.VectorType(_store_of(o)[0].operands[-1].type).shape[0] for o in walk(m.operation) if _is_pop(o)}
        numbers = {ir.VectorType(o.results[0].type).shape[0] for o in walk(m.operation)
                   if o.name == MiscLaneIdxOp.OPERATION_NAME}
    assert widths == {(XluPopOp.OPERATION_NAME, per_reg), (XluPushOp.OPERATION_NAME, per_reg)}, widths
    assert masks == {per_reg} and max(numbers) * 64 <= machine.VLEN_BITS, (masks, numbers)


def a_pattern_is_set_once_before_the_pushes_it_shapes():
    """ops_xlu_permute_i64's rows cross as two words under one pattern: each run sets it once with
    xlu_set_pattern and then pushes both words bare, as the v6e's vset.pattern.permute before its
    vperms. Breaks if a push carries its own pattern again, or a word sets the same pattern again."""
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(_after_cross_lane(PERMUTE_I64))
        seq = ["set" if _is_set(o) else "push" for o in walk(m.operation) if _is_set(o) or _is_push(o)]
    assert seq and seq[0] == "set", seq[:4]
    runs = " ".join(seq).split("set")[1:]
    assert all(r.split().count("push") >= 2 for r in runs), [r.split().count("push") for r in runs]


def _read_of(push):
    """The transfer_read whose rows a push carries."""
    o = push.operands[0].owner
    while o.name != TRANSFERS[0]:
        o = o.operands[0].owner
    return o


def rows_narrower_than_a_word_cross_packed_and_each_push_closes_its_tile():
    """Rows of 64 lanes into the other 64: a push holds the bits of the rows it read in words of 32 bits and ends its
    tile. Breaks if a row takes a word of its own, or if a pop waits for the pushes after its own."""
    for elt, rows, bits in (("bf16", 96, 16), ("i8", 128, 8), ("f32", 96, 32)):
        with ir.Context(), ir.Location.unknown():
            m = ir.Module.parse(f"""module attributes {{"ttg.threads-per-warp" = 128 : i32}} {{
  func.func @f(%src: memref<64x{rows}x{elt}, 1>, %dst: memref<128x{rows}x{elt}, 1>) {{
    "pytorchsim.convert_layout"(%src, %dst) <{{src_perm = array<i64: 0, 1>, dst_perm = array<i64: 0, 1>, into_window,
      static_offsets = array<i64: 64, 0>, static_sizes = array<i64: 64, {rows}>, static_strides = array<i64: 1, 1>}}>
      : (memref<64x{rows}x{elt}, 1>, memref<128x{rows}x{elt}, 1>) -> ()
    return
  }}
}}""")
            lower_convert_layout.run(m, subtarget=_target.load("tpuv6e"))
            pushes = [o for o in walk(m.operation) if _is_push(o)]
            got = [(ir.VectorType(o.operands[0].type), ir.VectorType(_read_of(o).results[0].type).shape[0],
                    "last" in o.attributes) for o in pushes]
        assert got and all(str(words.element_type) == "i32" and words.shape[0] * 32 == read * bits and last
                           for words, read, last in got), (elt, got)


CASES = [every_permute_transfer_is_in_bounds, a_partial_round_moves_a_register_of_rows,
         a_pattern_is_set_once_before_the_pushes_it_shapes,
         a_partial_round_stores_under_its_mask_and_reads_nothing,
         an_i64_partial_round_joins_its_high_word_under_the_mask,
         rows_narrower_than_a_word_cross_packed_and_each_push_closes_its_tile]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
