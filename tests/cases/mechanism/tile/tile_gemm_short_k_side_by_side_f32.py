"""tile_gemm_short_k_side_by_side.py of f32, whose copies take the cross-lane unit twice bf16's cycles: two taps go side
by side and the first alone. Breaks as that does, or if a half of an input's rows is rounded into the other's words."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tile_gemm_short_k_side_by_side import spec  # noqa: E402

SPEC = spec("fp32", "fp32")
