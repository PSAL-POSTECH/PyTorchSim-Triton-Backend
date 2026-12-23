"""The CPU a host binary is built for and runs on: x86-64 with AVX2 and FMA, or aarch64 with Armv8.2-A and the dot-product
instructions, as build flags and never a run-time dispatch; any other host is refused."""
import platform
import re

ISA = re.compile(r"^(sse\w*|ssse3|avx\w*|fma\w*|f16c|bmi\w*|abm|lzcnt|popcnt|movbe|adx|aes|vaes|pclmulqdq|vpclmulqdq|"
                 r"sha_ni|gfni|rdrand|rdseed|amx\w*)$")
"""The x86 flags read from /proc/cpuinfo; an arm64 host lists every `Features` token."""

TARGETS = {
    "x86_64": dict(required=("avx2", "fma"), llc="+avx2,+fma", cc=["-mavx2", "-mfma"], registers=16,
                   vector_bits=256),
    "aarch64": dict(required=("asimd", "asimddp"), llc="+neon,+dotprod", cc=["-march=armv8.2-a+dotprod"], registers=32,
                   vector_bits=128),
}
"""Per architecture: the /proc/cpuinfo features it needs, llc's -mattr, the C compiler's flags, its vector registers and their width in bits."""


class HostUnsupported(RuntimeError):
    """This host is none a host binary is built for."""


def arch():
    """This machine's architecture, refused when the host codegen builds for none like it."""
    if platform.machine() not in TARGETS:
        raise HostUnsupported(f"the host codegen builds for x86-64 (AVX2, FMA) or aarch64 (Armv8.2-A, dotprod), "
                              f"not {platform.machine()}")
    return platform.machine()


def target():
    """The build flags of this machine's architecture, refused when it is another or lacks a required feature."""
    t = TARGETS[arch()]
    lacks = missing(t["required"], read()["features"])
    if lacks:
        raise HostUnsupported(f"this {platform.machine()} CPU ({read()['model']}) lacks {', '.join(lacks)}, which the host codegen needs")
    return t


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


def built_for():
    """{model, features}: what a binary built now needs of the CPU that runs it."""
    return {"model": read()["model"], "features": list(target()["required"])}


def missing(recorded, current):
    """The recorded features this CPU lacks."""
    return sorted(set(recorded) - set(current))
