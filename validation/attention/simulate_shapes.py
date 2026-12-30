"""Time this suite's workloads in PyTorchSim's kernel bundle on --target with TOGSim exactly as validation/gemm does
(its runner, run here with kind, Hq, Hkv and S naming a workload, ranked by score elements); CI times every
workload. results.json holds the machine and per workload the exit code, cycles and what it ran on; exit 1 if any
failed."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("kind", "Hq", "Hkv", "S")


def score_elements(w):
    """The attention scores a workload computes: causal prefill the lower triangle per query head, decode one
    row, a decode step of a paged kernel (kind <kernel>_<KV type>_<n>seq) one row a sequence, a prefill step of its
    last T tokens (kind <kernel>_<KV type>_prefill<T>) their rows; SparseMLA the 512 entries it is given for a token."""
    if w["kind"].startswith("sparsemla"):
        return int(w["kind"].split("_")[2].removeprefix("prefill").removesuffix("seq")) * w["Hq"] * 512
    if w["kind"].endswith("seq"):
        return int(w["kind"].split("_")[2].removesuffix("seq")) * w["Hq"] * w["S"]
    if "prefill" in w["kind"]:
        T = int(w["kind"].partition("prefill")[2] or w["S"])
        return w["Hq"] * (T * (w["S"] - T) + T * (T + 1) // 2)
    return w["Hq"] * w["S"]


def gemm_runner():
    """validation/gemm/simulate_shapes.py as a module of its own name, so it never shadows this file."""
    path = os.path.join(os.path.dirname(HERE), "gemm", "simulate_shapes.py")
    spec = importlib.util.spec_from_file_location("gemm_simulate_shapes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sim = gemm_runner()

if __name__ == "__main__":
    sys.exit(sim.main(here=HERE, keys=KEYS, doc=__doc__, rank=score_elements))
