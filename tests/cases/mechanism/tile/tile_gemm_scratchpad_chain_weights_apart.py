"""tile_gemm_scratchpad_chain_rounds_apart.py's two dots over 256 columns, w in the scratchpad 512 rows a round and v
256 in the kernel's own buffer. Breaks if one stream stages the second round of one's weights from where the other's
is."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tile_gemm_scratchpad_chain_rounds_apart import spec  # noqa: E402

SPEC = spec(N=256, W=512)
