#!/usr/bin/env python3
"""Time the grouped matmuls of a mixture of experts on --target with TOGSim exactly as validation/gemm does (its runner):
vLLM TPU's gmm_v2 over the rows one chip gets, the matmul (down, or gate_up with its activation), the model, the phase and
the step's tokens naming a workload."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("kind", "llm", "phase", "tokens")


def gemm_runner():
    """validation/gemm/simulate_shapes.py as a module of its own name, so it never shadows this file."""
    path = os.path.join(os.path.dirname(HERE), "gemm", "simulate_shapes.py")
    spec = importlib.util.spec_from_file_location("gemm_simulate_shapes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sim = gemm_runner()

if __name__ == "__main__":
    sys.exit(sim.main(here=HERE, keys=KEYS, doc=__doc__, rank=lambda w: int(w["tokens"])))
