"""build.vector_spills on regalloc remarks as llc writes them for RISC-V: each allocation run (vector registers,
then scalar ones) reports the whole function and ends in its SpillReloadCopies. The last run is read, by the
vector keys alone (NumVectorSpills/NumVectorReloads).
    python3 tests/passes/spill_places_cases.py        exit 0 iff every case holds"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline.codegen.riscv import build  # noqa: E402


def _remark(function, spills, reloads, vspills=0, vreloads=0):
    vec = "".join(f"  - {k}: '{v}'\n" for k, v in (("NumVectorSpills", vspills),
                                                   ("NumVectorReloads", vreloads)) if v)
    return (f"--- !Missed\nPass: regalloc\nName: SpillReloadCopies\nFunction: {function}\nArgs:\n"
            f"  - NumSpills: '{spills}'\n  - NumReloads: '{reloads}'\n{vec}...\n")


def _read(text):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(text)
    try:
        return build.vector_spills(f.name)
    finally:
        os.unlink(f.name)


def the_last_run_of_a_function_is_the_one_read():
    """Breaks if both runs are summed (a vector spill counted twice) or a scalar spill counts."""
    got = _read(_remark("f", 0, 0, 4, 3) + _remark("f", 61, 99, 4, 3))
    assert tuple(got) == (4, 3), got


def the_functions_add_up():
    got = _read(_remark("f", 0, 0, 4, 3) + _remark("g", 0, 0, 1, 2))
    assert tuple(got) == (5, 5), got


def a_function_whose_vector_run_reports_nothing_counts_none():
    """Breaks if the scalar run's spills are taken for vector ones."""
    got = _read(_remark("f", 3, 3))
    assert tuple(got) == (0, 0), got


CASES = [the_last_run_of_a_function_is_the_one_read,
         the_functions_add_up,
         a_function_whose_vector_run_reports_nothing_counts_none]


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
