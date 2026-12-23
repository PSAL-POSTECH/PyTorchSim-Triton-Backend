"""Declaration of TOGSim's DMA engine (Core::dma_cycle, DMA::get_memory_access) for the generic scheduler: the
pytorchsim.transfer a TOG node issues. The form is scheduler.UNIT_FIELDS.

The model: one engine a core takes the transfers in the order they issue; the work-item goes on. The engine holds a
load dma_load_latency_cycles before its first request (a store dma_store_latency_cycles), the next transfer waits
behind it. A load's data is usable dma_load_ready_cycles after it has all arrived; a store's buffer is free once its
requests are out (its dma_store_ready_cycles only keeps the run going). The keys are TOGSim's, read from the machine
file as TOGSim reads them (0 unsaid).

A transfer of an argument the graph keeps in the scratchpad at no charge (Ctx.kept_on_chip) is none of the engine's:
the TOG leaves it out, so it holds the engine for nothing and its data is ready when it issues.

Not modelled: the engine's request issue (bytes / dram_req_size requests at icnt_injection_ports_per_core a cycle) and
the DRAM's own time: dram_req_size and the bandwidth are Ramulator's, from its config, not keys of the machine file."""

LOAD_HOLD, LOAD_READY, STORE_HOLD = "dma_load_latency_cycles", "dma_load_ready_cycles", "dma_store_latency_cycles"


def _step(op, role, state, tok, c):
    if c.kept_on_chip(op):
        return {"state": state}
    if c.is_load(op):
        return {"state": state, "use": {"engine": c.machine_key(LOAD_HOLD)}, "delay": c.machine_key(LOAD_READY)}
    return {"state": state, "use": {"engine": c.machine_key(STORE_HOLD)}}


def declare(g):
    g.declare_unit({
        "name": "dma",
        "doc": __doc__,
        "machines": ("pytorchsim_tpu", "pytorchsim_tpuv3", "pytorchsim_tpuv6e", "pytorchsim_tpurdu",
                     "pytorchsim_tpusau"),
        "encodings": (),
        "ops": {"pytorchsim.transfer": "async"},
        "resources": lambda c, sizes: {"transfers": 0},
        "rates": lambda c: {"engine": 1},
        "start": lambda c: (),
        "step": _step,
    })
