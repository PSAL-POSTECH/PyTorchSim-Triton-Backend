"""What pytorchsim's op verifiers refuse, on IR written here and parsed through the bindings.
    python3 tests/passes/op_verifier_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402

pytorchsim.register()


def _lane_id(lanes, elem):
    return _refusal(f'func.func @f() -> vector<4x{elem}> {{\n'
                    f'  %l = "pytorchsim.lane_id"() <{{lanes = {lanes} : i64}}> : () -> vector<4x{elem}>\n'
                    f'  return %l : vector<4x{elem}>\n}}\n')


def _refusal(text):
    """What a verifier says of the IR `text`; None where it holds."""
    with ir.Context(), ir.Location.unknown():
        try:
            ir.Module.parse(text)
        except ir.MLIRError as e:
            return str(e)
    return None


def a_lane_id_whose_element_cannot_hold_the_last_lane_is_refused():
    """Breaks if lane_id takes an element type too narrow for lanes - 1 (its range inference would then
    build an APInt the width cannot hold), or refuses one wide enough."""
    for lanes, elem in ((256, "i8"), (2, "i1"), (128, "index"), (1 << 40, "i64")):
        assert _lane_id(lanes, elem) is None, (lanes, elem)
    for lanes, elem in ((512, "i8"), (3, "i1")):
        said = _lane_id(lanes, elem)
        assert said and f"cannot hold lane {lanes - 1}" in said, (lanes, elem, said)


def _padded_view(starts, bounds, strides="8, 1", sources=("64x32xbf16",), view="64x4x8xbf16"):
    names, types = ", ".join(f"%{k}" for k in range(len(sources))), [f"memref<{s}, 1>" for s in sources]
    return _refusal(f"""func.func @f({", ".join(f"%{k}: {t}" for k, t in enumerate(types))}) {{
  %v = "pytorchsim.padded_view"({names}) <{{starts = array<i64: {starts}>, strides = array<i64: {strides}>,
    bounds = array<i64: {bounds}>}}> : ({", ".join(types)}) -> memref<{view}, 1>
  return
}}""")


def a_padded_view_with_a_row_its_source_has_not_is_refused():
    """4 x 8 rows of a source of 32: from row 1 on the last is row 32 unless the bounds leave it out, from row -9 on the
    first two are rows -9 and -1 unless they do, and with the 4 ten rows apart the last is row 37. Breaks if a view may
    read beside its source."""
    whole = "0, 4, 0, 8"
    for start, bounds, strides in ((0, whole, "8, 1"), (1, "0, 4, 0, 7", "8, 1"), (-9, "1, 4, 1, 8", "8, 1"),
                                   (0, "0, 3, 0, 8", "10, 1"), (-10, "1, 4, 0, 8", "10, 1")):
        assert _padded_view(start, bounds, strides) is None, (start, bounds, strides)
    for start, bounds, strides in ((1, whole, "8, 1"), (-9, "1, 4, 0, 8", "8, 1"), (0, whole, "10, 1")):
        said = _padded_view(start, bounds, strides)
        assert said and "of a source of 32" in said, (start, bounds, strides, said)
    for bounds, strides, want in (("0, 4, 0, 9", "8, 1", "of an axis of 8"), ("2, 2, 0, 8", "8, 1", "of an axis of 4"),
                                  ("0, 4", "8, 1", "each of those axes"), (whole, "1", "a stride for each axis"),
                                  (whole, "-8, 1", "a stride of -8")):
        said = _padded_view(0, bounds, strides)
        assert said and want in said, (bounds, strides, said)
    for source in ("32x32xbf16", "64x32xf32", "64x4x8xbf16"):
        said = _padded_view(0, whole, sources=(source,))
        assert said and "[lanes, rows]" in said, (source, said)


def each_source_of_a_padded_view_has_the_lanes_and_the_rows_of_its_share():
    """Two sources, 32 lanes each: the second is read from lane 32 on, so it has 64, and by its own start and bounds."""
    both, whole = ("32x32xbf16", "64x24xbf16"), "0, 4, 0, 8"
    assert _padded_view("0, 0", f"{whole}, 0, 3, 0, 8", sources=both) is None
    for starts, bounds, sources, want in (
            ("0, 0", f"{whole}, {whole}", both, "of a source of 24"),
            ("0, 0", f"{whole}, 0, 3, 0, 8", ("32x32xbf16", "32x24xbf16"), "the lanes of its share"),
            ("0", f"{whole}, 0, 3, 0, 8", both, "for each source a start"),
            ("0, 0, 0", ", ".join([whole] * 3), ("64x32xbf16",) * 3, "64 lanes among 3 sources")):
        said = _padded_view(starts, bounds, sources=sources)
        assert said and want in said, (starts, bounds, sources, said)


CASES = [a_lane_id_whose_element_cannot_hold_the_last_lane_is_refused,
         a_padded_view_with_a_row_its_source_has_not_is_refused,
         each_source_of_a_padded_view_has_the_lanes_and_the_rows_of_its_share]


def main():
    bad = 0
    for case in CASES:
        try:
            case()
            print(f"ok    {case.__name__}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {e}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
