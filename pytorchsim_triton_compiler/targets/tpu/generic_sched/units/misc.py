"""Declaration of the TPU's misc unit (tpu::Misc, Coprocessor examples/tpu/misc.hpp) for the generic scheduler: its
compute instructions, each a function of its operands. Data and small pure functions, no scheduler code. The form is
scheduler.UNIT_FIELDS.

The model (misc.hpp): an in-order queue of 2 x tpu_misc_issue_width instructions (configure, 51-59) of which
tpu_misc_issue_width a cycle are taken (cycle(), 64-79: issue_.utilize(1) per instruction, set_width(width)); each
writes its values and completes in the cycle it is taken (values(), complete()). Its compute instructions --
vlane_idx (each lane's number), pack (two f32 registers into one of bf16 pairs), unpack_lo / unpack_hi, minimum /
maximum (88-99, 108-163) -- read their source registers and write vd, and nothing else: the unit keeps no state
between them (its only member besides the queue and the issue port is the DMA, which these never touch). None of
them faults (apply() returns "" for them; only a transfer can fault, 64-76).

So every op here is "pure" (scheduler.ROLE_DOC): no state, no order of its own. Its Step states its timing only:
  delay     1: the cycle after its issue its result is written (taken the next cycle at the earliest: the core hands
            it to the unit's queue on issue, and cycle() takes it);
  interval  1 / tpu_misc_issue_width: the unit takes that many a cycle (the model's default width 2 when the machine
            states none, configure: config.uint(WIDTH_KEY, 2)).

Encodings: the compiler's own table, to_vcix.MISC_ENCODINGS (misc.hpp:24-42): vlane_idx sf.vc.v.i 0; minimum /
maximum / pack sf.vc.v.vv 0 / 1 / 2 (the VCIX dialect's vcix.v.sv); unpack_lo / unpack_hi sf.vc.v.iv 2 with the field
at 19:15 8 / 9 -- the same form and opcode as the special-function unit's vsin .. vatan (units/eup.py, field 0..3):
the field tells them apart (encoding.py). The DMA instructions (custom-1) are no VCIX instruction of the compute forms
and are not declared here."""

WIDTH = "tpu_misc_issue_width"
DEFAULT_WIDTH = 2           # misc.hpp configure: config.uint(WIDTH_KEY, 2)

def _step(op, role, state, tok, c):
    return {"state": state, "delay": 1, "interval": 1.0 / c.key(WIDTH, DEFAULT_WIDTH)}


def declare(g):
    from ..encoding import encoding
    from ...to_vcix import MISC_ENCODINGS, MISC_OP
    encodings = tuple(encoding(form, opcode, **({} if imm is None else {"imm": imm}))
                      for form, opcode, imm in MISC_ENCODINGS.values())
    # the dialect's ops, and every instruction (a kernel can state those of the generic call's forms: vlane_idx and
    # the unpacks)
    ops = {MISC_OP + name: "pure" for name in MISC_ENCODINGS}
    ops.update({e: "pure" for e in encodings})
    g.declare_unit({
        "name": "misc",
        "doc": __doc__,
        # every model that holds a tpu::Misc: tpu.cc:19, tpuv3.cc:30, tpuv6e.cc:30, tools/sched_oracle/rdu_model
        # tpurdu.cc:27
        "machines": ("pytorchsim_tpu", "pytorchsim_tpuv3", "pytorchsim_tpuv6e", "pytorchsim_tpurdu"),
        "encodings": encodings,
        "ops": ops,
        # no state: what it holds is nothing, whatever the order
        "resources": lambda c, sizes: {"instructions": 0},
        "start": lambda c: (),
        "step": _step,
    })
