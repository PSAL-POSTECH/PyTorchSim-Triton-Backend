"""The instruction-set features of the CPU this process runs on (from /proc/cpuinfo), which a host binary built with
-mcpu=native needs again at run time: the build records them, the run refuses a CPU that lacks one."""
import re

ISA = re.compile(r"^(sse\w*|ssse3|avx\w*|fma\w*|f16c|bmi\w*|abm|lzcnt|popcnt|movbe|adx|aes|vaes|pclmulqdq|vpclmulqdq|"
                 r"sha_ni|gfni|rdrand|rdseed|amx\w*)$")
"""The x86 flags code generation can use; an arm64 host lists every `Features` token."""


def read():
    """{model, features}: the CPU's model name and its sorted ISA feature tokens, empty when /proc/cpuinfo has none."""
    model, feats = "unknown CPU", set()
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                key, _, val = line.partition(":")
                key = key.strip().lower()
                if key == "model name" and model == "unknown CPU":
                    model = val.strip()
                elif key == "flags":
                    feats |= {t for t in val.split() if ISA.match(t)}
                elif key == "features":
                    feats |= set(val.split())
                if (key in ("flags", "features")) and feats:
                    break
    except OSError:
        pass
    return {"model": model, "features": sorted(feats)}


def vector_bits(features):
    """512 on a CPU with AVX-512F, else None: the width LLVM is asked to prefer (it keeps 256 on many AVX-512 CPUs)."""
    return 512 if "avx512f" in features else None


def missing(recorded, current):
    """The recorded features this CPU lacks."""
    return sorted(set(recorded) - set(current))
