#!/usr/bin/env python3
"""Put the kernels of a bundle PyTorchSim wrote (its scripts/ci/bundle.py) into validation/pytorchsim:
    python3 validation/take_bundle.py BUNDLE [--into DIR]
A workload whose files differ from those here is replaced whole. The compiler's own hash, which every compiler change
moves, is not a difference. A workload BUNDLE does not hold stays as it is: the kernels written by hand, and those
PyTorchSim failed to build. bundle.json becomes BUNDLE's, so it names the PyTorchSim commit these kernels are up to
date with. Nothing is changed unless every kernel file taken loads under this checkout's KernelSpec. Prints the
workloads replaced and added. Stdlib only: it runs on the CI host."""
import argparse
import importlib.util
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
HASH = re.compile(rb"'backend_hash': '[0-9a-fA-F]+'")


def workloads(bundle):
    return sorted(n for n in os.listdir(bundle) if os.path.isfile(os.path.join(bundle, n, "manifest.json")))


def files(root):
    """{path under root: contents, less the compiler's hash}."""
    out = {}
    for d, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for n in names:
            path = os.path.join(d, n)
            with open(path, "rb") as fh:
                data = fh.read()
            out[os.path.relpath(path, root)] = HASH.sub(b"", data) if n.endswith(".py") else data
    return out


def why_not(path):
    """Why the kernel file at `path` does not load here, or None."""
    spec = importlib.util.spec_from_file_location("taken_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        mod.SPEC
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle")
    ap.add_argument("--into", default=os.path.join(HERE, "pytorchsim"))
    args = ap.parse_args()
    sys.dont_write_bytecode = True
    new, here = workloads(args.bundle), set(workloads(args.into))
    if not new:
        raise SystemExit(f"{args.bundle} holds no workload")
    taken = [n for n in new
             if n not in here or files(os.path.join(args.bundle, n)) != files(os.path.join(args.into, n))]
    bad = {}
    for n in taken:
        for path in files(os.path.join(args.bundle, n)):
            why = why_not(os.path.join(args.bundle, n, path)) if path.endswith("_spec.py") else None
            if why:
                bad[os.path.join(n, path)] = why
    if bad:
        raise SystemExit("\n".join([f"{len(bad)} kernel files do not load here, nothing taken:"]
                                   + [f"  {p}: {why}" for p, why in list(bad.items())[:10]]))
    for n in taken:
        shutil.rmtree(os.path.join(args.into, n), ignore_errors=True)
        shutil.copytree(os.path.join(args.bundle, n), os.path.join(args.into, n),
                        ignore=shutil.ignore_patterns("__pycache__"))
        print(("replaced " if n in here else "added ") + n)
    shutil.copyfile(os.path.join(args.bundle, "bundle.json"), os.path.join(args.into, "bundle.json"))


if __name__ == "__main__":
    main()
