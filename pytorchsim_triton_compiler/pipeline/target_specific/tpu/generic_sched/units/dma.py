"""Declaration of TOGSim's DMA engine (Core::dma_cycle, DMA::get_memory_access) for the generic scheduler: the
pytorchsim.transfer a TOG node issues. The form is scheduler.UNIT_FIELDS.

The model: one engine a core takes the transfers in the order they issue; the work-item goes on. The engine holds a
load dma_load_latency_cycles before its first request (a store dma_store_latency_cycles), the next transfer waits
behind it. A load's data is usable dma_load_ready_cycles after it has all arrived; a store's buffer is free once its
requests are out (its dma_store_ready_cycles only keeps the run going). The keys are TOGSim's, read from the machine
file as TOGSim reads them (0 unsaid).

A transfer of an argument the graph keeps in the scratchpad at no charge (Ctx.kept_on_chip) is none of the engine's:
the TOG leaves it out, so it holds the engine for nothing and its data is ready when it issues.

The transfers share the DRAM's bandwidth (Subtarget.dram_bytes_per_cycle): one also holds the engine for its bytes over the
bytes a core cycle, as v6e's compiler counts one (the first's latency, then bytes over HBM bytes a cycle)."""

import math

TRANSFER = "pytorchsim.transfer"
LOAD_HOLD, LOAD_READY, STORE_HOLD = "dma_load_latency_cycles", "dma_load_ready_cycles", "dma_store_latency_cycles"


def _bytes_time(op, c):
    from ......dialect import pytorchsim
    if not c.dram_bytes_per_cycle:
        return 0
    tx = getattr(op, "operation", op).opview
    return math.ceil(math.prod(pytorchsim.moved_shape(op)) * tx.sram.type.element_type.width / 8 / c.dram_bytes_per_cycle)


def _step(op, role, state, tok, c):
    if c.kept_on_chip(op):
        return {"state": state}
    under_way = _bytes_time(op, c)
    if c.is_load(op):
        return {"state": state, "use": {"engine": c.machine_key(LOAD_HOLD) + under_way}, "delay": c.machine_key(LOAD_READY)}
    return {"state": state, "use": {"engine": c.machine_key(STORE_HOLD) + under_way}}


def declare(g):
    g.declare_unit({
        "name": "dma",
        "doc": __doc__,
        "machines": ("pytorchsim_tpu", "pytorchsim_tpuv3", "pytorchsim_tpuv6e"),
        "encodings": (),
        "ops": {"pytorchsim.transfer": "async"},
        "resources": lambda c, sizes: {"transfers": 0},
        "rates": lambda c: {"engine": 1},
        "start": lambda c: (),
        "step": _step,
    })
