"""The order generic_sched gives a block (critical.py, OrderBlock.cpp).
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
      "result": True, "boundary": False, "noinst": False, "settles": False, "life": None,
      "role": None, "asyn": False, "asyn_load": False, "async_lat": 0, "served": None, "push_delay": 0, "ahead": 0, "queue": None,
      "producers": [], "escapes": False, "load": False, "store": False, "mask": False, "assoc": None}
LISTS = ("completes", "cells", "holds", "room", "amt")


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
                store_buffer=None, scalar_slots=None, vset_cycles=None, on_demand=set(), registers=REGISTERS,
                widest_group=GROUP, lives=[],
                amounts={}, pools={})


def _ordered(m, **settings):
    """(the order, the most registers it holds)."""
    b = critical.block(m)
    order = b.order(critical.settings(settings), [])["order"]
    return order, b.live_registers(order)["peak"]


def an_op_goes_early_though_the_registers_do_not_hold_its_value():
    """Breaks if the order is held back to what the registers hold: the values that pile up behind slow ops are the register
    allocator's to store, as the reference's are, and the units idle where a chain waits for the one ahead of it."""
    m = _model(_chains(12, latency=10))
    order, held = _ordered(m)
    stores = [order.index(x) for x in range(2, m["n"], 3)]
    assert held > REGISTERS and min(stores) > max(order.index(x) for x in range(1, 13, 3)), f"{held} held, {order}"


def a_value_the_core_would_store_is_made_at_its_reader():
    """Breaks if what is computed of a stored value is computed ahead of a busy reader and stored in turn: the reader
    then takes a second read, and the core a second store, for each."""
    ops, count = [{}], 24
    made = [len(ops) + k for k in range(count)]
    ops += [{} for _ in made]
    taken = [len(ops) + 2 * k + 1 for k in range(count)]
    for k in range(count):      # the readers one after the other, as a unit takes them
        ops += [{"reads": [0, made[k]]}, dict(_store(taken[k] - 1), behind=[taken[k - 1]] if k else made, lat=8)]
    order, _ = _ordered(_model(ops))
    far = [k for k in taken if order.index(k) - order.index(k - 1) > REGISTERS // GROUP]
    assert len(far) < REGISTERS // GROUP, f"{len(far)} of {count} made ahead: {order}"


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


def what_the_registers_do_not_hold_takes_the_scratchpads_ports():
    """Breaks if an order's cycles leave out the ports that storing a value and reading it back take beside the block's own loads
    and stores: of two orders the one the registers do not hold was then taken, though the loads leave no port for what it moves."""
    half, ops, chains = {"regs": GROUP // 2, "mops": GROUP // 2, "lat": 9}, [], 16
    for _ in range(chains):
        at = len(ops)
        ops += [dict(half, **_load()) for _ in range(SLOTS["load"])]
        ops += [dict(half, reads=[at, at + 1, at + 2]), dict(_store(at + 3), mops=GROUP // 2)]
    for value in range(SLOTS["load"], 5 * chains // 2, 5):      # half of them are read once more, behind every chain
        ops += [dict(half, reads=[value]), dict(_store(len(ops)), mops=GROUP // 2)]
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


CASES = [an_op_goes_early_though_the_registers_do_not_hold_its_value,
         a_value_the_core_would_store_is_made_at_its_reader,
         waits_go_side_by_side_only_where_the_registers_hold_what_stands_before_them,
         what_the_registers_do_not_hold_takes_the_scratchpads_ports,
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
