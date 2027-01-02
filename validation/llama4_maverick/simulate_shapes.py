#!/usr/bin/env python3
"""Time what one of 8 tensor-parallel chips computes of Llama 4 Maverick's decoder layers in PyTorchSim's kernel
bundle on --target with TOGSim exactly as validation/gemm does (its runner), section, name, the step's tokens T and
the context S naming a workload. A name is <layer>_<step>: dense, a layer with one MLP; moe, one with 16 of the 128
experts and a shared one; nope, moe without the rotary embedding; prefill, a prompt of S tokens; decode, one token
over S. --ci leaves out nope, whose kernels but one are moe's, and the prefills of moe over more than CI_TOKENS
tokens."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("section", "name", "T", "S")
#: The CI cap of a layer with experts: PyTorchSim takes 62 minutes for its prefill of 512 tokens, 103 for 1024.
CI_TOKENS = 128


def under_cap(w):
    """Whether --ci times a workload: every dense layer, and moe's decode and its prefill of up to CI_TOKENS tokens."""
    layer, _ = w["name"].split("_")
    return layer == "dense" or layer == "moe" and w["T"] <= CI_TOKENS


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
