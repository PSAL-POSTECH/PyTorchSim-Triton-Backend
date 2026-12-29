"""rpa_prefill_bf16.py's prefill step on prompts of 128 tokens, where v3's KV block is 64: fewer keys than the state has
copies, so the scores take the first 64 copies of the max."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rpa_prefill_bf16 import spec  # noqa: E402

SPEC = spec(128, (128, 75))
