"""Declaration of the TPU's misc unit (tpu::Misc, Coprocessor examples/tpu/misc.hpp) for the generic scheduler: its
compute instructions, each a function of its operands. Data and small pure functions, no scheduler code. The form is
scheduler.UNIT_FIELDS.

The model (misc.hpp): an in-order queue of 2 x tpu_misc_issue_width instructions (configure, 51-59) of which
tpu_misc_issue_width a cycle are taken (cycle(), 64-79: issue_.utilize(1) per instruction, set_width(width)); each
is done tpu_misc_latency_cycles after its issue. Its compute instructions --
vlane_idx (each lane's number), the pack and the unpacks, minimum / maximum -- read their source registers and
write vd, and nothing else: the unit keeps no state between them (its only member besides the queue and the issue
port is the DMA, which these never touch). None of them faults (apply() returns "" for them; only a transfer can
fault, 64-76).

So every op here is "pure" (scheduler.ROLE_DOC): no state, no order of its own. Its Step states its timing only:
  delay     tpu_misc_latency_cycles, from its issue to its result's reader's (a key the machine must state, as the
            model requires it);
  interval  1 / tpu_misc_issue_width: the unit takes that many a cycle (a key the machine must state: the model
            requires it, configure: examples::required).
All but vlane_idx also take slots of the core's vector ALU, tpu_misc_valu_slots for each register they write: one on a
TPU v6e (tpu-perf-archive runs/v6e/hw/vector_slots/2026-12-28_pallas).

Encodings: the compiler's own table, to_vcix.MISC_ENCODINGS (the ops the compiler writes: vlane_idx sf.vc.v.i 0;
minimum / maximum / pack sf.vc.v.vv 0 / 1 / 2 (the VCIX dialect's vcix.v.sv); unpack_lo / unpack_hi / unpack_b11
sf.vc.v.iv 2 with the field at 19:15 8 / 9 / 10 -- the same form and opcode as the special-function unit's vsin ..
vatan (units/eup.py, field 0..3): the field tells them apart (encoding.py). The DMA instructions (custom-1) are no
VCIX instruction of the compute forms and are not declared here."""

WIDTH, LATENCY, SLOTS = "tpu_misc_issue_width", "tpu_misc_latency_cycles", "tpu_misc_valu_slots"
TAKES_SLOTS = ("pack", "unpack_lo", "unpack_hi", "unpack_b11", "minimum", "maximum")


def _step(op, role, state, tok, c):
    return {"state": state, "delay": c.key(LATENCY), "interval": 1.0 / c.key(WIDTH)}


def declare(g):
    from ..encoding import encoding
    from ...to_vcix import MISC_ENCODINGS, MISC_OP
    encodings = {name: encoding(form, opcode, **({} if imm is None else {"imm": imm}))
                 for name, (form, opcode, imm) in MISC_ENCODINGS.items()}
    # the dialect's ops, and every instruction (a kernel can state those of the generic call's forms: vlane_idx and
    # the unpacks)
    ops = {MISC_OP + name: "pure" for name in MISC_ENCODINGS}
    ops.update({e: "pure" for e in encodings.values()})
    g.declare_unit({
        "name": "misc",
        "doc": __doc__,
        # every model that holds a tpu::Misc: tpu.cc, tpuv3.cc, tpuv6e.cc
        "machines": ("pytorchsim_tpu", "pytorchsim_tpuv3", "pytorchsim_tpuv6e"),
        "encodings": tuple(encodings.values()),
        "ops": ops,
        "slots": {encodings[name]: SLOTS for name in TAKES_SLOTS},
        # no state: what it holds is nothing, whatever the order
        "resources": lambda c, sizes: {"instructions": 0},
        "start": lambda c: (),
        "step": _step,
    })
