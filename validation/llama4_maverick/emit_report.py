#!/usr/bin/env python3
"""results.json + shapes.csv + the measured v6e steps of Llama 4 Maverick's decoder layers -> report.html, summary.md
and results.csv, as validation/resnet50 writes its own: the kernels of the layer summed against the measured time."""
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
    resnet50_report().main("Llama 4 Maverick layer", ("section", "name", "T", "S"),
                           [os.path.join(HERE, "tpu_v6e_llama4_maverick_layer_jax.csv")], __doc__,
                           "PyTorchSim's for what one of 8 tensor-parallel chips computes of a decoder layer, as vLLM "
                           "TPU writes it", "the step's, each step after a pause of 20 ms")
