"""The order generic_sched gives a block (critical.py, OrderBlock.cpp): of stage 2's order and the one within the vector
registers, the one the core, which issues in order, is done with first, the values its registers do not hold stored and read back;
and where it puts the wait for a transfer (scheduler.py, Sched.put_idle_waits_last).
    python3 tests/passes/block_order_cases.py        exit 0 iff every case holds"""
import os
import sys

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
