"""lower_convert_layout: a pop of an exchange takes as many registers as the scratchpad takes of a store in a cycle, and
those of two cross-lane units (tpuv6e) take turns: one part is stored while the units give the next.
    python3 tests/passes/xlu_pop_width_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_convert_layout  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.pytorchsim_tpu import XluPopOp  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402


def _pops(src, dst, dims):
    """(unit, rows) of each pop, in order, a loop's once, of the move of a buffer of `src` into one of `dst`."""
    m = ir.Module.parse(f"""module attributes {{"ttg.threads-per-warp" = 128 : i32}} {{
  func.func @f(%src: memref<{src}, 1>, %dst: memref<{dst}, 1>) {{
    "pytorchsim.convert_layout"(%src, %dst) <{{{dims}}}> : (memref<{src}, 1>, memref<{dst}, 1>) -> ()
    return
  }}
}}
""")
    lower_convert_layout.run(m, subtarget=_target.load("tpuv6e"))
    return [(ir.IntegerAttr(o.attributes["unit"]).value if "unit" in o.attributes else 0,
             ir.VectorType(o.results[0].type).shape[0])
            for o in walk(m.operation) if o.name == XluPopOp.OPERATION_NAME]


def a_transposes_tiles_are_popped_two_registers_at_a_time():
    """Tiles of 128 bf16 rows, a register 16 of them: four tiles, two a turn, and one alone. Breaks if a pop takes a
    tile's eight registers at once."""
    got = _pops("128x128x4xbf16", "128x128x4xbf16",
                "dst_perm = array<i64: 1, 2, 0>, src_perm = array<i64: 2, 1, 0>")
    assert got == [(0, 32), (1, 32)] * 2, got
    got = _pops("128x128xbf16", "128x128xbf16", "dst_perm = array<i64: 1, 0>, src_perm = array<i64: 0, 1>")
    assert got == [(0, 32)], got


def an_all_gathers_tiles_are_popped_two_registers_at_a_time():
    """512 f32 values, four in each lane: four tiles of 128 rows, a register 8 of them."""
    got = _pops("512xf32", "1x512xf32",
                "added_dims = array<i64: 0>, dst_perm = array<i64: 0, 1>, src_perm = array<i64: 0>")
    assert got == [(0, 16), (1, 16)] * 2, got


CASES = [a_transposes_tiles_are_popped_two_registers_at_a_time, an_all_gathers_tiles_are_popped_two_registers_at_a_time]


def main():
    failed = 0
    with ir.Context(), ir.Location.unknown():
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
