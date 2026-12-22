"""rpa_decode_bf16.py's decode step over an E4M3 KV cache with a scale for K and one for V, as vLLM TPU runs it with
kv_cache_dtype="fp8": the matrix unit takes the cached K and V as they are stored, under bf16 queries."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rpa_decode_bf16 import spec  # noqa: E402

SPEC = spec("float8_e4m3fn", "*fp8e4nv", 0.5, 0.75)
