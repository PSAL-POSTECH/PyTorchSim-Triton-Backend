"""xlu_move: the tpu target's own op, `pytorchsim_tpu.xlu_move`(src, dst) {mode, rounds} -- one move
of the cross-lane unit, which lower_convert mints and lower_xlu_moves lowers; no SLOT, so not a pass."""

XLU_MOVE_OP = "pytorchsim_tpu.xlu_move"

#: the move it is (xlu.XLU_MODES) and the rounds that carry it
MODE_ATTR, ROUNDS_ATTR = "mode", "rounds"

QUEUE_KEY = "tpu_xlu_input_entries"

# The slots of the unit's output queue. A tile's result (examples/tpu/xlu.hpp slots()) is a slot an element
# pushed for a move or a fold, a slot a lane for an exchange; one larger than the queue faults, so the
# lowerings cut a move's or a fold's pushes into tiles of at most this many elements, each popped before
# the next is pushed.
OUTPUT_KEY = "tpu_xlu_output_entries"


def output_entries(subtarget):
    """The subtarget's OUTPUT_KEY; a machine that does not state it is refused."""
    from ...contract.target import TargetError
    if OUTPUT_KEY not in subtarget.cp:
        raise TargetError(f"{subtarget.name}: the coprocessor block does not state {OUTPUT_KEY}, the slots of "
                          f"the cross-lane unit's output queue that bound a tile's result")
    return int(subtarget.cp[OUTPUT_KEY])


def batches(sizes, cap):
    """`sizes` (elements, in order) cut into runs of consecutive indices, each run's elements at most `cap`,
    a run as long as it can be; None when one alone is over `cap`."""
    if any(n > cap for n in sizes):
        return None
    out, held = [], cap + 1
    for i, n in enumerate(sizes):
        if held + n > cap:
            out.append([])
            held = 0
        out[-1].append(i)
        held += n
    return out


#: how many XLUs a move's rounds take turns on (unsaid: one, whose pushes and pops name no unit)
UNITS_KEY = "tpu_xlu_units"

#: slots of finished results an XLU holds
RESULT_KEY = OUTPUT_KEY

#: a push or pop's unit (rd[3:0] of xlu_push, rs2 of xlu_pop), and the push that closes its tile (rd[4])
UNIT_ATTR, LAST_ATTR = "unit", "last"


def refuse(name, op, why):
    raise NotImplementedError(
        f"{name} cannot be lowered on the cross-lane unit ({why}); "
        f"materialize_layouts must not mint one this cannot take: {op}")
