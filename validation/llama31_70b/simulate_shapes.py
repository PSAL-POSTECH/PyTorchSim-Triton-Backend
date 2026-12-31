#!/usr/bin/env python3
"""Time Llama-3.1-70B's decoder layer in PyTorchSim's kernel bundle on --target with TOGSim exactly as validation/gemm does
(its runner), section, name, the step's tokens T and the context S naming a workload. Section "layer" is the layer as one
program: prefill, a prompt whose q, k and v weights are matrices; prefill_weight_copies, the same with weights of three axes,
which the step copies to another layout as vLLM TPU's does; decode, one token over S. Section "op" is a piece of it alone, its
inputs in DRAM; validation/quick.txt names the two that are short enough for every push. --ci leaves out the layers over more
than CI_TOKENS tokens, and prefill, whose kernels are those of prefill_weight_copies but for q, k and v's."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("section", "name", "T", "S")
#: The CI cap: a matmul of the prefill of 2048 tokens takes over 20 minutes to time, one of 4096 over 40.
CI_TOKENS = 1024


def under_cap(w):
    """Whether --ci times a workload: an op, or a layer that does what the measured step does, over at most CI_TOKENS tokens."""
    return w["section"] == "op" or w["S"] <= CI_TOKENS and w["name"] != "prefill"


def gemm_runner():
    """validation/gemm/simulate_shapes.py as a module of its own name, so it never shadows this file."""
    path = os.path.join(os.path.dirname(HERE), "gemm", "simulate_shapes.py")
    spec = importlib.util.spec_from_file_location("gemm_simulate_shapes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sim = gemm_runner()

if __name__ == "__main__":
    sys.exit(sim.main(here=HERE, keys=KEYS, doc=__doc__, in_ci=under_cap))
