#!/usr/bin/env python3
"""results.json + shapes.csv + the measured v6e steps of Llama-3.1-70B's decoder layer -> report.html, summary.md and
results.csv, as validation/resnet50 writes its own: the kernels of the layer, or of a piece of it, summed against the measured
time."""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def resnet50_report():
    """validation/resnet50/emit_report.py under its own module name."""
    path = os.path.join(os.path.dirname(HERE), "resnet50", "emit_report.py")
    spec = importlib.util.spec_from_file_location("resnet50_emit_report", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    resnet50_report().main("Llama-3.1-70B layer", ("section", "name", "T", "S"),
                           [os.path.join(HERE, "tpu_v6e_llama31_70b_layer_jax.csv")], __doc__,
                           "PyTorchSim's for a decoder layer as vLLM TPU writes it, or for a piece of it alone",
                           "the step's, whose prefill copies q, k and v's weights to another layout; o_proj's is its "
                           "kernel's in that step")
