"""What assign_layouts gives graphs of one dimension.
    python3 tests/passes/layout_assignment_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.contract.layout_assignment import INPUT, SAME, Op, assign_layouts  # noqa: E402


def a_scan_of_one_dimension_is_laid_out():
    read = Op(INPUT, (64,))
    scan = Op(SAME, (64,), args=(read,), part="scan", axis=0)
    assign_layouts([read, scan], [scan], 128)


if __name__ == "__main__":
    for name, case in list(globals().items()):
        if callable(case) and case.__module__ == __name__:
            case()
            print("ok", name)
