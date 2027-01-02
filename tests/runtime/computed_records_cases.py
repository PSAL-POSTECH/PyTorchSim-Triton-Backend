"""The records of values a loop computes are the values the run used: each kernel stores the row it takes at every trip
in `u`, and the record files of its run hold it for the trip, behind the one read before the loop if there is one.
    python3 tests/runtime/computed_records_cases.py        exit 0 iff every case holds"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from host_records_match_qemu_cases import _compile  # noqa: E402
from pytorchsim_triton_compiler.contract import kernel_object as ko  # noqa: E402
from pytorchsim_triton_compiler.runtime import togsim_input  # noqa: E402

CASES = [f"mechanism/rtattr/rtattr_{name}_tog" for name in (
    "pointer_chase_in_loop", "two_levels_in_one_trip", "table_the_kernel_writes", "row_reduced_in_a_loop_of_data")]


def _case(case, workdir):
    """None when one record of each program holds the rows it stored in `u`; else what the records hold."""
    for flags in (["--tog"], ["--from", "qemu", "--to", "qemu"]):
        ok, said = _compile(case, workdir, *flags)
        if not ok:
            return f"{flags} failed: {said[-400:]}"
    runtime = os.path.join(workdir, "runtime")
    workers = range(len([n for n in os.listdir(os.path.join(runtime, ko.RUNTIME_ATTRIBUTE_DIR)) if n.endswith(".rec")]))
    records = togsim_input.collect_records(ko.read(workdir), runtime, workers)
    used = np.fromfile(os.path.join(runtime, "u.raw"), np.int32).reshape(len(records.keys), -1)
    for k, key in enumerate(sorted(records.keys)):
        held = {i: list(map(int, v)) for (program, i), (extents, v) in records.attributes.items()
                if program == key and len(extents) == 1}
        before = [[]] + [[int(v[0])] for (program, _), (extents, v) in records.attributes.items()
                         if program == key and len(extents) == 0]
        rows = list(map(int, used[k]))
        if not any(v and s + v + [0] * (len(rows) - len(s) - len(v)) == rows for s in before for v in held.values()):
            return f"program {key} used {rows}, its records hold {held}"
    return None


def main():
    failed = 0
    for case in CASES:
        with tempfile.TemporaryDirectory() as workdir:
            why = _case(case, workdir)
        print(("PASS" if why is None else "FAIL") + f"  {case}" + ("" if why is None else f": {why}"))
        failed += why is not None
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
