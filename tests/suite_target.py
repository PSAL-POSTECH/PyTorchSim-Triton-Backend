"""The default subtarget. run.py and pytorchsim-compile read NAME; subtarget_cases holds the Dockerfile
and env.sh.in, which cannot import it, to it."""
NAME = "tpuv6e"

# A load chunk's cycles the cost cases price a copy's load at, as the v6e's machine file stated them before its loads
# went to dma_load_ready_cycles alone (TOGSim 57ef5b5): with none, a copy its load does is always that load's.
LOAD_CHUNK_CYCLES = 27


def priced_machine(d, **cp):
    """The suite's machine file as one written in `d` whose loads take LOAD_CHUNK_CYCLES a chunk, its coprocessor keys
    `cp` as given times their value: its path, for PYTORCHSIM_COMPILE_TARGET."""
    import os
    import yaml
    from pytorchsim_triton_compiler.contract import target
    src = target.resolve(os.environ.get("PYTORCHSIM_COMPILE_TARGET", NAME))
    m = yaml.safe_load(open(src))
    m["dma_load_latency_cycles"] = LOAD_CHUNK_CYCLES
    for key, times in cp.items():
        m["coprocessor"][key] = int(m["coprocessor"][key]) * times
    path = os.path.join(d, os.path.basename(src))
    yaml.safe_dump(m, open(path, "w"))
    return path
