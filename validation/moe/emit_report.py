#!/usr/bin/env python3
"""results.json + shapes.csv + the measured v6e rows of gmm_v2 -> report.html, summary.md and results.csv, as
validation/resnet50 writes its own: the simulated time of the kernel against the measured time of its op."""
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
    resnet50_report().main("MoE gmm_v2", ("kind", "llm", "phase", "tokens"), [os.path.join(HERE, "tpu_v6e_gmm_v2.csv")],
                           __doc__, "Triton ports of tokamax's gmm_v2", "the kernel's")
