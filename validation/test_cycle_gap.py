#!/usr/bin/env python3
"""cycle_gap.py's arithmetic where a slip would read as a finding: when a verdict may be given, that the parts add up
to the total, and that a unit counted in occupied cycles is no lower limit."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cycle_gap as g  # noqa: E402


def error(sim, total, compute=None, measured=None, spread=None, scope="kernel"):
    w = (spread or 0) / 100
    m = g.measurement(total, scope, "test", total * (1 - w), total * (1 + w))
    return g.error_of(sim, dict(m, compute=measured), compute, 5)


# The verdict needs every value the measurement can stand for to agree.
assert error(1040, 1000)["total"]["verdict"] == "inside"
assert error(1040, 1000, spread=4)["total"]["verdict"] == "cannot tell"
assert error(1200, 1000, spread=4)["total"]["verdict"] == "outside"
# A module's time is an upper limit of the kernel's: a longer simulation is outside, a shorter one says nothing.
assert error(1200, 1000, scope="module")["total"]["verdict"] == "outside"
assert error(700, 1000, scope="module")["total"]["verdict"] == "cannot tell"
# The spread printed as the verdict's limit is where it changes.
for sim in (700, 1040, 1200):
    w = g.certain_up_to(100 * (sim / 1000 - 1), 5)
    exact = error(sim, 1000)["total"]["verdict"]
    assert error(sim, 1000, spread=w - 0.01)["total"]["verdict"] == exact
    assert error(sim, 1000, spread=w + 0.01)["total"]["verdict"] == "cannot tell"

# Parts that cancel are both outside while the total is inside, and they add up to it.
e = error(1010, 1000, compute=600, measured=400)
assert e["compute"]["difference"] + e["rest"]["difference"] == e["total"]["difference"] == 10
assert [e[k]["verdict"] for k in ("compute", "rest", "total")] == ["outside", "outside", "inside"]
# A kernel is no shorter than its compute: the rest is largest where both are at the low end of the total's spread.
assert abs(error(1500, 1000, compute=600, measured=950, spread=10)["rest"]["percent_high"] - 100) < 1e-9
# Without a measured compute only limits, from both parts being at least zero.
assert error(1900, 1000, compute=1500)["bounds"] == {"compute": [500, 1500], "rest": [-600, 400]}

units = {"Vpu": {"capacity": 1, "unit_of_work": "cycles"}, "MXU.rows": {"capacity": 4, "unit_of_work": "rows"}}
tile = g.tile_of({"tile": 0, "runs": 1, "cycles": 100, "admitted": {"Vpu": 90, "MXU.rows": 80}}, units)
assert (tile["unit"], tile["floor"], tile["busy"]) == ("MXU.rows", 20.0, {"Vpu": 90.0})

# A tile's arguments go by the transfers' numbers, which count every parameter; a buffer a tile fills has none.
tog = """ "togsim.dma"(%0) {arg_id = 1 : i32, read_bufs = [], write_bufs = [4]} : (index) -> ()
 "togsim.compute"() {read_bufs = [4, 5], tile_id = 0 : i64, write_bufs = [6]} : () -> ()
 "togsim.compute"() {read_bufs = [6], tile_id = 1 : i64, write_bufs = [7]} : () -> ()
 "togsim.dma"(%0) {arg_id = 2 : i32, read_bufs = [7], write_bufs = []} : (index) -> ()"""
assert g.arguments_of(tog, ["n", "x", "out"]) == {0: (["x"], []), 1: ([], ["out"])}
print("cycle_gap: ok")
