"""The order generic_sched gives a block (critical.py, OrderBlock.cpp): of stage 2's order and the one within the vector
registers, the one the core, which issues in order, is done with first, the values its registers do not hold stored and read back;
and where it puts the wait for a transfer (scheduler.py, Sched.put_idle_waits_last).
    python3 tests/passes/block_order_cases.py        exit 0 iff every case holds"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import critical  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched.scheduler import Sched  # noqa: E402

pytorchsim.register()

WIDTH, REGISTERS, GROUP = 8, 32, 8
SLOTS = {"valu": 4, "load": 3, "store": 2}
OP = {"kind": "value", "cls": "valu", "mops": GROUP, "lat": 1, "regs": GROUP, "vt": (32, GROUP, 1024), "vector": True,
      "result": True, "boundary": False, "span_cycles": 0, "noinst": False, "settles": False, "life": None, "const": False,
      "role": None, "asyn": False, "async_lat": 0, "push_delay": 0, "ahead": 0, "producer": None, "regs_as_operand": 0,
      "escapes": False, "load": False, "store": False, "mask": False, "assoc": None}
LISTS = ("completes", "cells", "holds", "room", "amt", "stands")


def _load():
    return {"kind": "access", "cls": "load", "load": True, "lat": 2}


def _store(value):
    return {"kind": "access", "cls": "store", "store": True, "regs": 0, "result": False, "reads": [value]}


def _chains(count, latency):
    """A block of `count` chains: a register group loaded, one op of `latency` on it, its result stored."""
    ops = []
    for _ in range(count):
        ops += [_load(), {"lat": latency, "reads": [len(ops)]}, _store(len(ops) + 1)]
    return ops


def _model(ops):
    fields = {k: [o.get(k, v) for o in ops] for k, v in OP.items()}
    reads = [o.get("reads", []) for o in ops]
    preds = [sorted({*r, *o.get("behind", [])}) for r, o in zip(reads, ops)]
    return dict(fields, n=len(ops), reads=reads, preds=preds, **{k: [o.get(k, []) for o in ops] for k in LISTS}, held0={}, budget={},
                width=WIDTH, valu=SLOTS["valu"], ports=(SLOTS["load"], SLOTS["store"], 4), mem=None, mem_issue=None,
                store_buffer=None, vset_cycles=None, on_demand=set(), registers=REGISTERS, widest_group=GROUP, lives=[],
                amounts={}, pools={})


LOOP = {"kind": "unknown", "cls": None, "mops": 0, "regs": 0, "result": False, "vt": None, "vector": False, "boundary": True}


def _next_trips_tile(reader):
    """A transfer the model gives 10 cycles, eight chains that share nothing with it and take longer, its wait, and `reader`,
    which comes behind the wait: the model, and where the wait stands."""
    ops = [{"kind": "access", "cls": "op", "asyn": True, "async_lat": 10, "regs": 0, "result": False, "vt": None, "vector": False}]
    for _ in range(8):
        ops += [_load(), {"reads": [len(ops)]}, _store(len(ops) + 1)]
    wait = len(ops)
    ops += [{"cls": None, "mops": 1, "regs": 0, "result": False, "vt": None, "vector": False, "settles": True, "behind": [0],
             "completes": [0]}, dict(reader, behind=[wait])]
    return _model(ops), wait


def _in_order(m, order):
    """The cycle the last op of `order` is issued in when none is issued before the one ahead of it (no vsetvli: one vector
    configuration)."""
    used, ready, now = {}, {}, 0
    for x in order:
        now = max([now] + [ready[p] for p in m["reads"][x]])
        left = m["mops"][x]
        while True:
            c = used.setdefault(now, dict.fromkeys(SLOTS, 0))
            cls = m["cls"][x]
            most = min(SLOTS[cls] - c[cls], WIDTH - sum(c.values()))
            if cls != "valu":
                most = min(most, m["ports"][2] - c["load"] - c["store"])
            took = min(left, most)
            c[cls] += took
            left -= took
            if not left:
                break
            now += 1
        ready[x] = now + m["lat"][x]
    return now


def _ordered(m, **settings):
    """(the order, its cycles issued in order, the most registers it holds)."""
    b = critical.block(m)
    order = b.order(critical.settings(settings), [])["order"]
    return order, _in_order(m, order), b.live_registers(order)["peak"]


def the_order_within_the_registers_is_taken_when_the_core_is_done_with_it_first():
    """Stage 2's calendar lets a chain's op go before the chain ahead of it, so by its own cycles its order is the shorter; the
    core issues that order later than the one within the registers, and spills with it."""
    m = _model(_chains(12, latency=10))
    _, placed, over = _ordered(m, within_registers=False)
    _, cycles, held = _ordered(m)
    assert over > REGISTERS, f"stage 2's order holds {over} registers: nothing to choose"
    assert held <= REGISTERS, f"{held} registers held of {REGISTERS}"
    assert cycles < placed, f"{cycles} cycles in order, stage 2's order {placed}"


def stage_2_s_order_stays_when_it_holds_no_more_registers_and_is_no_longer():
    m = _model(_chains(24, latency=1))
    order, _, held = _ordered(m)
    placed, _, over = _ordered(m, within_registers=False)
    assert over <= REGISTERS and order == placed, f"another order taken, {held} registers held for {over}"


def a_unit_s_result_is_taken_behind_what_its_readers_need_beside_it():
    """Breaks if a result is popped while the value added to it is still to be made: its unit's queue holds it for nothing, a register
    group does not."""
    ops, pops, total = [], [], []
    for _ in range(10):
        beside = len(ops)
        ops += [_load(), _load(), {"reads": [beside, beside + 1], "lat": 6}, {"kind": "unit", "role": ("mxu", "pop"), "behind": pops[-1:]},
                {"reads": [beside + 3, beside + 2] + total[-1:]}]
        pops.append(beside + 3)
        total.append(beside + 4)
    _, _, held = _ordered(_model(ops + [_store(total[-1])]))
    assert held <= REGISTERS, f"{held} registers held of {REGISTERS}"


def an_op_that_frees_registers_goes_at_once_with_what_it_needs():
    """Breaks if the last reader of a value keeps its place because something else it reads is not there yet: the values such readers
    would free stay in registers until then."""
    ops, chains = [], 10
    for _ in range(chains):
        ops += [_load(), _store(len(ops))]
    for k in range(chains):
        ops += [dict(_load(), regs=4, mops=4), {"reads": [2 * k, len(ops)], "regs": 4, "mops": 4}, dict(_store(len(ops) + 1), mops=4)]
    _, _, held = _ordered(_model(ops))
    assert held <= REGISTERS, f"{held} registers held of {REGISTERS}"


def an_op_whose_unit_hands_its_result_over_at_once_waits_for_nothing_beside_it():
    """Breaks if such an op is put behind what the reader of its result needs too, as a pop is: that may stand behind a loop the op
    itself does not, and the loop was then ordered twice, and the block for ever."""
    log = {"kind": "unit", "cls": "unit", "role": ("exp unit", "sync"), "lat": 4, "reads": [0]}
    m = _model([_load(), LOOP, dict(_load(), behind=[1]), log, {"reads": [2, 3]}, _store(4)])
    order = critical.block(m).order(critical.settings(), [])["order"]
    assert sorted(order) == list(range(m["n"])) and order.index(1) < order.index(2), order


def a_branch_that_yields_a_scalar_keeps_its_place():
    """Breaks if such a branch, which makes no register value, counts as an address does, made wherever it is needed: what frees
    registers and reads its value then took it along ahead of its place, it was ordered twice, and the block for ever."""
    branch = {"cls": None, "mops": 0, "regs": 0, "vt": None, "vector": False, "boundary": True}
    m = _model([_load(), _store(0), branch, _load(), {"reads": [2, 3]}, {"reads": [0, 4]}, _store(5)])
    order = critical.block(m).order(critical.settings(), [])["order"]
    assert sorted(order) == list(range(m["n"])) and order.index(2) < order.index(4), order


def a_result_popped_ahead_of_a_loop_brings_nothing_along_from_behind_it():
    """Breaks if the pop, taken before the loop with the value it reads, takes what the reader of its result needs too, which stands
    behind the loop: the loop was then ordered twice, and the block for ever."""
    pop = {"kind": "unit", "role": ("mxu", "pop"), "reads": [0]}
    m = _model([_load(), _store(0), LOOP, dict(_load(), behind=[2]), pop, {"reads": [3, 4]}, _store(5)])
    order = critical.block(m).order(critical.settings(), [])["order"]
    assert sorted(order) == list(range(m["n"])) and order.index(2) < order.index(3), order


def a_long_chain_is_ordered_in_seconds():
    """Breaks if what frees registers is looked for along all of a chain from each of its ops on, though what is held for readers
    behind it is more than there is to free: 4,000 ops took 20 seconds, and twice as many eight times that."""
    ops, last = [_load(), _load()], 1
    for _ in range(2000):
        at = len(ops)
        ops += [{"reads": [last, 0]}, {"reads": [last, 0]}, {"reads": [at, at + 1]}, _store(at + 2)]
        last = at + 2
    b, start = critical.block(_model(ops)), time.process_time()
    order = b.order(critical.settings(), [])["order"]
    took = time.process_time() - start
    assert sorted(order) == list(range(len(ops))) and took < 30, f"{took:.0f} s for {len(ops)} ops"


def a_wait_only_the_core_s_own_ops_come_behind_is_the_last_of_what_stands_before_it():
    """Breaks if the core waits for a tile the next trip reads while ops of this trip are left: it issues nothing meanwhile, and
    how long a transfer takes is known when it runs only."""
    m, wait = _next_trips_tile(_load())
    early = critical.block(m).order(critical.settings(), [])["order"].index(wait)
    Sched.put_idle_waits_last(m)
    late = critical.block(m).order(critical.settings(), [])["order"].index(wait)
    assert early < wait, "the wait stands last without the rule: nothing to choose"
    assert late == wait, f"{wait - late} ops of this trip left at the wait"


def a_wait_a_transfer_comes_behind_keeps_its_place():
    """Breaks if a transfer is started later than it may be: it would run while the core works."""
    m, wait = _next_trips_tile({"kind": "access", "cls": "op", "asyn": True, "async_lat": 10, "regs": 0, "result": False, "vt": None,
                                "vector": False})
    before = [list(p) for p in m["preds"]]
    Sched.put_idle_waits_last(m)
    assert m["preds"] == before, f"the wait comes behind {m['preds'][wait]}, not {before[wait]}"


def a_wait_no_instruction_needs_gets_no_edge():
    """Breaks if the wait for a kernel's last store, which only its buffer's release or the wait for another store stands behind,
    weighs on the order of the ops before it: a short matmul took its first product out before the wait for its next inputs."""
    release = {"cls": None, "mops": 0, "regs": 0, "result": False, "vt": None, "vector": False, "noinst": True}
    for behind in (release, dict(release, noinst=False, settles=True)):
        m, wait = _next_trips_tile(behind)
        before = [list(p) for p in m["preds"]]
        Sched.put_idle_waits_last(m)
        assert m["preds"] == before, f"the wait comes behind {m['preds'][wait]}, not {before[wait]}"


CASES = [the_order_within_the_registers_is_taken_when_the_core_is_done_with_it_first,
         stage_2_s_order_stays_when_it_holds_no_more_registers_and_is_no_longer,
         an_op_whose_unit_hands_its_result_over_at_once_waits_for_nothing_beside_it,
         a_branch_that_yields_a_scalar_keeps_its_place,
         a_unit_s_result_is_taken_behind_what_its_readers_need_beside_it,
         an_op_that_frees_registers_goes_at_once_with_what_it_needs,
         a_result_popped_ahead_of_a_loop_brings_nothing_along_from_behind_it,
         a_long_chain_is_ordered_in_seconds,
         a_wait_only_the_core_s_own_ops_come_behind_is_the_last_of_what_stands_before_it,
         a_wait_a_transfer_comes_behind_keeps_its_place,
         a_wait_no_instruction_needs_gets_no_edge]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
