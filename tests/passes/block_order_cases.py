"""The order generic_sched gives a block (critical.py, OrderBlock.cpp): stage 2's where the vector registers hold its values, else
the one made within them, in which a value stands in registers no longer than its readers need.
    python3 tests/passes/block_order_cases.py        exit 0 iff every case holds"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import critical  # noqa: E402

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
                amounts={}, pools={}, load_to_use=2, stack_registers=8192)


def _ordered(m, **settings):
    """(the order, the most registers it holds)."""
    b = critical.block(m)
    order = b.order(critical.settings(settings), [])["order"]
    return order, b.live_registers(order)["peak"]


def the_order_within_the_registers_is_taken_where_stage_2_s_holds_more():
    """Stage 2's calendar lets a chain's op go before the chain ahead of it: with the ops slow, their values pile up."""
    m = _model(_chains(12, latency=10))
    _, over = _ordered(m, within_registers=False)
    _, held = _ordered(m)
    assert over > REGISTERS, f"stage 2's order holds {over} registers: nothing to choose"
    assert held <= REGISTERS, f"{held} registers held of {REGISTERS}"


def stage_2_s_order_stays_where_the_registers_hold_its_values():
    """Breaks if the other order is taken all the same: it knows no more of the machine, and a decode kernel's work then stood behind
    the wait for a transfer that stage 2 had put it beside."""
    m = _model(_chains(24, latency=1))
    order, held = _ordered(m)
    placed, over = _ordered(m, within_registers=False)
    assert over <= REGISTERS and order == placed, f"another order taken, {held} registers held for {over}"


def an_op_that_frees_registers_goes_at_once_with_what_it_needs():
    """Breaks if the last reader of a value keeps its place because something else it reads is not there yet: the values such readers
    would free stay in registers until then."""
    ops, chains = [], 10
    for _ in range(chains):
        ops += [_load(), _store(len(ops))]
    for k in range(chains):
        ops += [dict(_load(), regs=4, mops=4), {"reads": [2 * k, len(ops)], "regs": 4, "mops": 4}, dict(_store(len(ops) + 1), mops=4)]
    _, held = _ordered(_model(ops))
    assert held <= REGISTERS, f"{held} registers held of {REGISTERS}"


def a_sum_takes_its_terms_one_after_another():
    """Breaks if a run of sums, each the only reader of the one before, is emitted in the program's order: its terms, loaded ahead of
    it from the last one on, then all stand in registers at once, and deform_conv2d's waited for its last transfer first."""
    ops, terms = _chains(12, latency=10), 9
    first = len(ops)
    ops += [_load() for _ in range(terms)]
    for k in range(1, terms):
        ops.append({"reads": [len(ops) - 1, first + terms - 1 - k]})
    _, held = _ordered(_model(ops + [_store(len(ops) - 1)]))
    assert held <= REGISTERS, f"{held} registers held of {REGISTERS}"


def waits_go_side_by_side_only_where_the_registers_hold_what_stands_before_them():
    """Breaks if the waits are put side by side behind every op that needs none of them though the registers do not hold what those
    ops make: it counts fewer cycles, and a running maximum of 1,024 trips then stored more a lane than the scratchpad has."""
    none = {"cls": None, "mops": 0, "regs": 0, "vt": None, "vector": False, "result": False}
    ops, chains = [dict(none, asyn=True, async_lat=56), dict(none, settles=True, behind=[0], completes=[0])], 16
    for _ in range(chains):
        at, half = len(ops), {"regs": GROUP // 2, "mops": GROUP // 2}
        ops += [_load()] + [dict(_load(), regs=2, mops=2, behind=[1])] * 2
        for k in (1, 2):
            ops += [dict(half, reads=[at, at + k]), dict(_store(len(ops)), mops=GROUP // 2)]
    _, held = _ordered(_model(ops))
    assert held <= REGISTERS, f"{held} registers held of {REGISTERS}"


def a_branch_that_yields_a_scalar_keeps_its_place():
    """Breaks if such a branch, which makes no register value, counts as an address does, made wherever it is needed: what frees
    registers and reads its value then took it along ahead of its place, it was ordered twice, and the block for ever."""
    branch = {"cls": None, "mops": 0, "regs": 0, "vt": None, "vector": False, "boundary": True}
    m = _model([_load(), _store(0), branch, _load(), {"reads": [2, 3]}, {"reads": [0, 4]}, _store(5)])
    order = critical.block(m).order(critical.settings(), [])["order"]
    assert sorted(order) == list(range(m["n"])) and order.index(2) < order.index(4), order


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


CASES = [the_order_within_the_registers_is_taken_where_stage_2_s_holds_more,
         stage_2_s_order_stays_where_the_registers_hold_its_values,
         an_op_that_frees_registers_goes_at_once_with_what_it_needs,
         a_sum_takes_its_terms_one_after_another,
         waits_go_side_by_side_only_where_the_registers_hold_what_stands_before_them,
         a_branch_that_yields_a_scalar_keeps_its_place,
         a_long_chain_is_ordered_in_seconds]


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
