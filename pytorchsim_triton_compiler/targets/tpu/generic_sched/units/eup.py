"""Declaration of the special-function unit's EUP (tpu::Sfu, cop/examples/tpu/sfu.hpp) for the generic scheduler:
data and small pure functions, no scheduler code. The form is scheduler.UNIT_FIELDS (a state machine).

The model (sfu.hpp): sfu_push queues its registers in the input queue, as many a cycle as it has room for (104-111);
one register a cycle enters a pipeline of tpu_sfu_latency_cycles stages (76); a finished register joins the output
queue, or stays at the pipeline's head while the output queue is full (72-74), and then the whole pipeline stops:
vcix_cp.hpp Pipeline: blocked() = the head is finished; no row ages and none enters while blocked (242, 270-280).
sfu_pop takes a push's registers back in push order (113-123). Both queues are tpu_sfu_queue_registers registers
(configure, 50-58).

State machine: one FIFO of registers (unitkit.fifo): pushes add their registers, pops take the oldest. What it
holds is bounded by what the unit is GUARANTEED to hold whatever the timing ("resources"). Beside it (unitkit.beside)
a stateless guard: a push or pop whose elements are not 32 bits is a fault (sfu.hpp head(): supported())."""

QUEUE, LATENCY = "tpu_sfu_queue_registers", "tpu_sfu_latency_cycles"


def _amount(op, role, c):
    # the registers an instruction moves are its register group (cp::group_size; sfu.hpp:95, 105-118)
    if role == "push":
        return {"registers": c.register_group(op.operands[0])}
    return {"registers": -c.register_group(op.results[0])}


def _resources(c, sizes):
    """The input queue and the output queue (2 x tpu_sfu_queue_registers), and the stalled pipeline's guaranteed
    share between them (unitkit.stalling_line: the generic argument, with the pops' sizes in it; counted by the body
    as every unit's line is). The pipeline is tpu_sfu_latency_cycles stages, one register a cycle
    (configure 50-58: eup_.configure(latency, 1)).
    Not covered by the argument, and why it still holds here: the special functions (sfu.<function>, sf.vc.v.iv)
    share this pipeline and the in-order instruction queue (sfu.hpp:63-76, 125): one issued while the head is
    stalled waits forever (its eup_.push fails and the sfu_pop that would free it is behind it). They are declared
    by no unit, PURE or ORDERED, so a kernel with one is a compile error (check_declared) until they are declared
    as this unit's ops -- a declaration that must then make them a fault where the line may be stalled."""
    from .. import unitkit
    q = c.key(QUEUE)
    return {"registers": (2 * q, unitkit.stalling_line(q, c.key(LATENCY), sizes.get("registers")))}


def _width(op, role, gs, c):
    """sfu_push and sfu_pop take 32-bit elements only: sfu.hpp head() faults on any other SEW (supported(): push
    and pop `in.sew_bits == 32`) -- in every state, so the guard keeps no state."""
    value = op.operands[0] if role == "push" else op.results[0]
    return gs, _width_why(c, value, role)


def _width_why(c, value, role):
    from .. import unitkit
    return unitkit.width_fault(c, value, (32,), "sfu_" + role)


def declare(g):
    from .. import unitkit
    start, step = unitkit.fifo(
        _amount,
        lambda op, c: 1,        # one pop takes one push's registers back, as the lowering pops them
        # its last register enters c.registers cycles after its first (one a cycle), then the stages
        lambda op, c: c.key(LATENCY) + c.register_group(op.operands[0]))
    # the element width check beside the FIFO (unitkit.beside; a guard with no state)
    start, step = unitkit.beside(start, step, lambda c: (), _width)
    g.declare_unit({
        "name": "eup",
        "doc": __doc__,
        "machines": ("pytorchsim_tpuv6e", "pytorchsim_tpurdu"),
        # sfu_push: sf.vc.vv 3; sfu_pop: sf.vc.v.x 3 (to_vcix._eup_push / _eup_pop)
        "encodings": ("vcix.vv#3", "vcix.v.x#3"),
        "ops": {
            "pytorchsim_tpu.eup.push": "push",
            "pytorchsim_tpu.eup.pop": "pop",
        },
        "resources": _resources,
        "start": start,
        "step": step,
    })
