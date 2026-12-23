"""The 8-bit float converts of Zvfofp8min (fp8_to_zvfp8), on a machine whose isa names the extension. The suite's
machine does not name it, so the kernels of tests/passes/fp8_zvfofp8min are compiled and run here for that machine
with the extension added to its isa, each judged as the sweep judges a kernel: its outputs under QEMU against its
reference, or the refusal its KernelSpec expects.
    python3 tests/passes/fp8_zvfofp8min_cases.py        exit 0 iff every kernel holds"""
import glob
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import suite_target  # noqa: E402
os.environ.setdefault("PYTORCHSIM_COMPILE_TARGET", suite_target.NAME)
from pytorchsim_triton_compiler.contract import target  # noqa: E402

KERNELS = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fp8_zvfofp8min", "*.py")))


def _machine(d):
    """The machine file the suite compiles for, copied into `d` with target.FP8_EXTENSION in its isa."""
    import yaml
    src = target.resolve(os.environ["PYTORCHSIM_COMPILE_TARGET"])
    m = yaml.safe_load(open(src))
    if target.FP8_EXTENSION not in m["isa"]:
        m["isa"] = list(m["isa"]) + [target.FP8_EXTENSION]
    out = os.path.join(d, os.path.basename(src))
    yaml.safe_dump(m, open(out, "w"))
    return out


def main():
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, PYTORCHSIM_COMPILE_TARGET=_machine(d))
        for kernel in KERNELS:
            name = os.path.splitext(os.path.basename(kernel))[0]
            r = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"), kernel,
                                "--workdir", os.path.join(d, name)], capture_output=True, text=True, env=env)
            if r.returncode:
                bad += 1
                print(f"FAIL  {name}: rc {r.returncode}\n{(r.stdout + r.stderr)[-2000:]}")
            else:
                print(f"ok    {name}")
    if not KERNELS:
        bad += 1
        print("FAIL  no kernel under tests/passes/fp8_zvfofp8min")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
