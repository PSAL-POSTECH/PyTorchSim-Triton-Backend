"""A tensor kept in the scratchpad between two kernels (KernelSpec.residents): y = x + 1 leaves y there, z = y * 2
reads it there, each its own ELF (resident_pair_kernels). Needs Spike; --timing also gem5 and TOGSim.
    python3 tests/runtime/resident_pair_cases.py [--timing]        exit 0 iff every case holds"""
import functools
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, os.path.dirname(HERE), HERE]
import numpy as np  # noqa: E402
from runtime import device, tog_record  # noqa: E402
from runtime.stages import time_launch  # noqa: E402
from pytorchsim_triton_compiler.contract import kernel_object as ko, placement as pl  # noqa: E402
from pytorchsim_triton_compiler.contract.stop import Reason, Refused  # noqa: E402
from resident_pair_kernels import C, COLUMNS, E, END, PAIRS, R, ROWS, T  # noqa: E402

WORK = None
LOAD, STORE = 0, 1


def use(arg, dir, cost, placement=ROWS):
    return dict(arg=arg, dir=dir, cost=cost, placement=None if cost != "copy" else placement)


def _compile(name, kw, tag):
    """`name` compiled under the spec fields `kw` through tog; (workdir, the process)."""
    path = os.path.join(WORK, f"{tag}.py")
    with open(path, "w") as fh:
        fh.write(f"import sys\nsys.path.insert(0, {HERE!r})\nimport resident_pair_kernels as k\n"
                 f"SPEC = k.spec({name!r}, **{kw!r})\n")
    wd = os.path.join(WORK, tag)
    return wd, subprocess.run([sys.executable, os.path.join(ROOT, "pytorchsim-triton-compiler"), path, "--workdir",
                               wd, "--tog", "--dump-passes"], cwd=ROOT, capture_output=True, text=True)


@functools.lru_cache(None)
def _built(name, *uses, on_chip=()):
    tag = "_".join([name, *(f"{a}{d}{c}" for a, d, c in uses), *(f"chip{a}" for a in on_chip)])
    kw = {"residents": [use(*u) for u in uses]} if uses else {"on_chip": on_chip} if on_chip else {}
    wd, p = _compile(name, kw, tag)
    assert p.returncode == 0, (p.stdout + p.stderr)[-900:]
    return wd


def _request(wd, runtime, raw):
    def run(stage, cmd, **kw):
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
        if p.returncode:
            raise device.DeviceError(f"{stage} exit code {p.returncode}: {(p.stdout + p.stderr)[-600:]}")
        return p
    return device.Launch(wd, ko.read(wd), runtime, raw, log=lambda s: None, run=run)


class Spad:
    """The harness's ledger of one scratchpad: what each resident holds, so a kernel that reads one nothing
    filled, or under another placement, is refused."""

    def __init__(self):
        self.held = {}

    def launch(self, wd, tensors, at=None, write_file=True):
        """Run `wd` over `tensors` {argument: array} with its residents `at`; {written argument: array}."""
        m = ko.read(wd)
        at = at or {}
        runtime = tempfile.mkdtemp(dir=WORK)
        regions = {m["args"][r["arg"]]["name"]: r for r in ko.resident_regions(m.get(ko.RESIDENTS, ()))}
        images = {}
        for n, r in regions.items():
            if not r["read"]:
                continue
            got = self.held.get((n, at[n]))
            if got is None or got[0] != r["placement"]:
                raise Refused(Reason.RESIDENT_LAUNCH, f"{m['name']} reads resident {n} at {at[n]} on "
                              f"{r['placement']}, which " + ("nothing filled" if got is None else f"holds {got[0]}"))
            images[n] = f"{n}.resident.raw"
            got[1].tofile(os.path.join(runtime, images[n]))
        if regions and write_file:
            ko.write_resident_addrs(runtime, m, at, images)
        raw = {}
        for a in m["args"]:
            raw[a["name"]] = os.path.join(runtime, f"{a['name']}.raw")
            tensors.get(a["name"], np.zeros(a["shape"], np.float32)).astype(np.float32).tofile(raw[a["name"]])
        device.get("qemu").launch(_request(wd, runtime, raw))
        out = {a["name"]: np.fromfile(raw[a["name"]], np.float32).reshape(a["shape"])
               for a in m["args"] if a["role"] != "in"}
        for n, r in regions.items():
            if r["written"]:
                self.held[n, at[n]] = (r["placement"], out[n])
        return out


X0 = np.random.default_rng(0).standard_normal((R, C)).astype(np.float32)
NANS = np.full((R, C), np.nan, np.float32)
TOP = 1 << 20


def _same_bits(a, b):
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def _refused(reason, call):
    try:
        call()
    except Refused as e:
        assert e.reason is reason, e
        return str(e)
    raise AssertionError(f"not refused for {reason.value}")


def _dmas(wd):
    events = tog_record.record(wd, ko.shape_args(ko.read(wd)))
    return {(e["arg"], e["dir"]) for e in events if e["op"] == "dma"}


def _text(wd, name):
    return open(os.path.join(wd, name)).read()


PRODUCER, CONSUMER = ("add_one", (1, "out", "copy")), ("times_two", (0, "in", "copy"))


def _pair(at):
    """z of the pair with y at lane offset `at`, its DRAM copy NaN for the consumer."""
    spad = Spad()
    y = spad.launch(_built(*PRODUCER), {"x": X0}, {"y": at})["y"]
    assert _same_bits(y, X0 + 1.0), "the producer's resident is not x + 1"
    return spad.launch(_built(*CONSUMER), {"y": NANS}, {"y": at})["z"]


def dma_is_the_kernel_without_residents():
    for name, u in (("add_one", (1, "out", "dma")), ("times_two", (0, "in", "dma"))):
        assert _text(_built(name), "tog.cpp") == _text(_built(name, u), "tog.cpp"), name


def free_is_on_chip():
    for name, u in (("add_one", (1, "out", "free")), ("times_two", (0, "in", "free"))):
        a, b = _built(name, u), _built(name, on_chip=(u[0],))
        assert _text(a, "tog.cpp") == _text(b, "tog.cpp") != _text(_built(name), "tog.cpp"), name


def copy_moves_no_y_by_dma_in_the_tog_or_the_ir():
    for (name, u), moved in ((PRODUCER, {(0, LOAD)}), (CONSUMER, {(1, STORE)})):
        wd = _built(name, u)
        assert _dmas(wd) == moved, _dmas(wd)
        assert {(t["arg"], t["dir"]) for t in tog_record.ir_transfers(wd)} == moved
        assert len(json.loads(_text(wd, "tile_types.json"))["compute_types"]) == 2, "the copy has no tile of its own"
        assert tog_record.check(wd)[0] == [], tog_record.check(wd)[0]


def z_is_the_reference_with_y_in_dram_nan():
    """Breaks if any byte of z comes from y's DRAM copy, or the resident is filled or read in another lane."""
    assert _same_bits(_pair(TOP - 4096), (X0 + 1.0) * 2.0)


def one_elf_serves_two_addresses():
    before = {wd: open(ko.artifact(wd, "elf"), "rb").read() for wd in (_built(*PRODUCER), _built(*CONSUMER))}
    low, high = _pair(2048), _pair(TOP - 8192)
    assert _same_bits(low, high) and _same_bits(low, (X0 + 1.0) * 2.0)
    assert all(open(ko.artifact(wd, "elf"), "rb").read() == b for wd, b in before.items())


def the_consumer_at_another_address_reads_other_bytes():
    """The control of the case above: the address is the launch's, so a wrong one gives wrong values."""
    spad = Spad()
    spad.launch(_built(*PRODUCER), {"x": X0}, {"y": 2048})
    spad.held["y", 8192] = (spad.held["y", 2048][0], NANS)
    assert np.isnan(spad.launch(_built(*CONSUMER), {"y": X0 + 1.0}, {"y": 8192})["z"]).all()


def inout_in_the_spad_out_to_dram_drops_the_load_alone():
    assert _dmas(_built("in_place")) == {(0, LOAD), (0, STORE)}
    for cost in ("copy", "free"):
        wd = _built("in_place", (0, "in", cost))
        assert _dmas(wd) == {(0, STORE)}, (cost, _dmas(wd))
        assert tog_record.check(wd)[0] == [], (cost, tog_record.check(wd)[0])
    spad = Spad()
    spad.held["y", 4096] = ([list(a) for a in ROWS], X0)
    got = spad.launch(_built("in_place", (0, "in", "copy")), {"y": NANS}, {"y": 4096})["y"]
    assert _same_bits(got, X0 * 2.0 + 1.0)


def inout_from_dram_out_to_the_spad_drops_the_store_alone():
    wd = _built("in_place", (0, "out", "copy"))
    assert _dmas(wd) == {(0, LOAD)}, _dmas(wd)
    assert _same_bits(Spad().launch(wd, {"y": X0}, {"y": 4096})["y"], X0 * 2.0 + 1.0)


def inout_both_ways_in_the_spad():
    wd = _built("in_place", (0, "in", "copy"), (0, "out", "copy"))
    assert _dmas(wd) == set(), _dmas(wd)
    spad = Spad()
    spad.held["y", 4096] = ([list(a) for a in ROWS], X0)
    assert _same_bits(spad.launch(wd, {"y": NANS}, {"y": 4096})["y"], X0 * 2.0 + 1.0)


def _stops(name, kw, tag, reason):
    wd, p = _compile(name, kw, tag)
    said = p.stdout + p.stderr
    got = json.loads(_text(wd, "failure.json")) if p.returncode else {}
    assert p.returncode and reason.value in json.dumps(got), (p.returncode, got, said[-500:])


def _on(name, tag, *uses):
    wd, p = _compile(name, {"residents": [use(*u) for u in uses]}, tag)
    assert p.returncode == 0, (p.stdout + p.stderr)[-900:]
    assert json.loads(_text(wd, "08-quality.json"))["moves"] == {}, "a tile crosses the lanes"
    return wd


def a_kernel_takes_its_residents_lane_axis():
    """Each kernel lays its tile out by the resident, either axis of y over the lanes, and z is the same bits."""
    spad = Spad()
    y = spad.launch(_on("add_one", "col_out", (1, "out", "copy", COLUMNS)), {"x": X0}, {"y": 8192})["y"]
    assert _same_bits(y, X0 + 1.0)
    z = spad.launch(_on("times_two", "col_in", (0, "in", "copy", COLUMNS)), {"y": NANS}, {"y": 8192})["z"]
    assert _same_bits(z, (X0 + 1.0) * 2.0)
    wd = _on("transposed_times_two", "row_t", (0, "in", "copy"))
    spad.held["y", 8192] = ([list(a) for a in ROWS], X0)
    assert _same_bits(spad.launch(wd, {"y": NANS}, {"y": 8192})["z"], X0.T * 2.0)


def a_dot_turns_for_its_resident():
    """x @ w left on rows or columns: no cross-lane move, and the bits it stores to DRAM."""
    w = np.random.default_rng(1).standard_normal((C, C)).astype(np.float32)
    want = Spad().launch(_built("matmul"), {"x": X0, "w": w})["y"]
    for tag, placement in (("mm_rows", ROWS), ("mm_cols", COLUMNS)):
        got = Spad().launch(_on("matmul", tag, (2, "out", "copy", placement)), {"x": X0, "w": w}, {"y": TOP - 8192})
        assert _same_bits(got["y"], want), tag


def a_padded_tile_copies_its_data_and_fills_the_rest():
    """A 1024x512 tile of the 512x256 y: the store leaves y whole, and the load's padding, which z sums, is its 3."""
    spad = Spad()
    y = spad.launch(_on("padded_add_one", "pad_out", (1, "out", "copy")), {"x": X0}, {"y": 65536})["y"]
    assert _same_bits(y, X0 + 1.0)
    from_dram = Spad().launch(_built("padded_sum"), {"y": y})["z"]
    assert np.all(from_dram[R:] == 3.0 * 2 * C), from_dram[R:]
    z = spad.launch(_on("padded_sum", "pad_in", (0, "in", "copy")), {"y": NANS}, {"y": 65536})["z"]
    assert _same_bits(z, from_dram)


def a_tile_cut_at_a_bound_that_moves_copies_each_program_s_part():
    """cut_times_two reads y's rows below R - T/2: its last program's tile keeps 64 of its 128 rows, which end
    inside a lap of the lanes, and the other lanes take the fill; z is the bits it is with y in DRAM."""
    want = Spad().launch(_built("cut_times_two"), {"y": X0})["z"]
    spad = Spad()
    spad.held["y", 8192] = ([list(a) for a in ROWS], X0)
    got = spad.launch(_on("cut_times_two", "moving", (0, "in", "copy")), {"y": NANS}, {"y": 8192})["z"]
    assert _same_bits(got, want)
    assert np.all(got[R - T // 2:] == 0.0), got[R - T // 2:]


def a_cut_store_that_leaves_lanes_idle_stops_the_compile():
    """cut_add_one stores y's rows below R - T/2 of its R: the lanes past them in the last lap are rows of y."""
    _stops("cut_add_one", {"residents": [use(1, "out", "copy")]}, "cut_out", Reason.RESIDENT_NOT_A_COPY)


def a_store_whose_rows_end_with_the_resident_s_inside_a_lap_copies_it():
    """y has E rows, which end inside a lap of the lanes: the last program's store fills that lap's other lanes,
    which are no row of y, and the load that reads it back fills them; y and z are the bits they are in DRAM."""
    x = X0[:E]
    spad = Spad()
    y = spad.launch(_on("end_add_one", "end_out", (1, "out", "copy", END)), {"x": x}, {"y": 8192})["y"]
    assert _same_bits(y, x + 1.0)
    want = Spad().launch(_built("end_times_two"), {"y": x + 1.0})["z"]
    z = spad.launch(_on("end_times_two", "end_in", (0, "in", "copy", END)), {"y": NANS[:E]}, {"y": 8192})["z"]
    assert _same_bits(z, want) and _same_bits(z, (x + 1.0) * 2.0)


def a_placement_no_tile_axis_meets_stops_the_compile():
    for name, u, tag in (("add_one", (1, "out"), "cross_out"), ("times_two", (0, "in"), "cross_in")):
        _stops(name, {"residents": [use(*u, "copy", PAIRS)]}, tag, Reason.RESIDENT_CROSS_LANE)


def an_address_in_the_kernels_own_buffers_is_refused():
    wd = _built(*CONSUMER)
    own = ko.read(wd)[ko.SPAD] * 2
    assert own > 0
    spad = Spad()
    spad.held["y", own - 32] = ([list(a) for a in ROWS], X0)
    _refused(Reason.RESIDENT_WINDOW, lambda: spad.launch(wd, {}, {"y": own - 32}))
    spad.held["y", own] = spad.held["y", own - 32]
    spad.launch(wd, {}, {"y": own})


def an_address_past_the_bank_or_off_its_row_is_refused():
    m = ko.read(_built(*CONSUMER))
    for at in (TOP - 4096 + 32, 4096 + 4):
        _refused(Reason.RESIDENT_WINDOW, lambda: ko.refuse_residents(m, {"y": at}))


def overlapping_residents_are_refused():
    m = ko.read(_built(*CONSUMER))
    _refused(Reason.RESIDENTS_OVERLAP, lambda: ko.refuse_residents(m, {"y": 8192}, live=[("w", 8192 + 4064, 64)]))
    ko.refuse_residents(m, {"y": 8192}, live=[("w", 8192 + 4096, 64)])


def a_resident_nothing_filled_is_refused():
    _refused(Reason.RESIDENT_LAUNCH, lambda: Spad().launch(_built(*CONSUMER), {"y": X0}, {"y": 4096}))


def a_launch_without_its_addresses_stops_by_name():
    try:
        Spad().launch(_built(*PRODUCER), {"x": X0}, {"y": 4096}, write_file=False)
    except device.DeviceError as e:
        assert "exit code 3" in str(e) and ko.RESIDENT_ADDRS_FILE in str(e), e
        return
    raise AssertionError("it ran")


def the_regions_fit_their_placement():
    r = ko.resident_regions(ko.read(_built(*PRODUCER))[ko.RESIDENTS])[0]
    assert r["bytes_per_lane"] == pl.lane_bytes(ROWS, 4, 128) == R // 128 * C * 4


def _timed(wd):
    """TOGSim's result for `wd`, and gem5's cycles of the last call of each tile."""
    runtime = tempfile.mkdtemp(dir=WORK)
    got = time_launch(_request(wd, runtime, {}))
    n = len(json.loads(_text(wd, "tile_types.json"))["compute_types"])
    return got, got["tile_cycles"][-n:]


def timing_samples_the_copy_alone_and_free_as_on_chip():
    rows = {}
    for name, arg, dir in (("add_one", 1, "out"), ("times_two", 0, "in")):
        for cost in ("dma", "copy", "free"):
            got, tiles = _timed(_built(name, (arg, dir, cost)))
            rows[name, cost] = got["total_cycles"], tiles
            print(f"      {name} y {cost}: TOGSim {got['total_cycles']} cycles, gem5 tiles {got['tile_cycles']}")
        chip, _ = _timed(_built(name, on_chip=(arg,)))
        free, _ = _timed(_built(name, (arg, dir, "free")))
        assert (chip["total_cycles"], chip["tile_cycles"]) == (free["total_cycles"], free["tile_cycles"])
        assert len(rows[name, "copy"][1]) == 2 and min(rows[name, "copy"][1]) > 0, rows


CASES = [dma_is_the_kernel_without_residents, free_is_on_chip, copy_moves_no_y_by_dma_in_the_tog_or_the_ir,
         z_is_the_reference_with_y_in_dram_nan, one_elf_serves_two_addresses,
         the_consumer_at_another_address_reads_other_bytes, inout_in_the_spad_out_to_dram_drops_the_load_alone,
         inout_from_dram_out_to_the_spad_drops_the_store_alone, inout_both_ways_in_the_spad,
         a_kernel_takes_its_residents_lane_axis, a_dot_turns_for_its_resident,
    a_padded_tile_copies_its_data_and_fills_the_rest, a_tile_cut_at_a_bound_that_moves_copies_each_program_s_part,
    a_cut_store_that_leaves_lanes_idle_stops_the_compile,
    a_store_whose_rows_end_with_the_resident_s_inside_a_lap_copies_it,
    a_placement_no_tile_axis_meets_stops_the_compile, an_address_in_the_kernels_own_buffers_is_refused,
         an_address_past_the_bank_or_off_its_row_is_refused, overlapping_residents_are_refused,
         a_resident_nothing_filled_is_refused, a_launch_without_its_addresses_stops_by_name,
         the_regions_fit_their_placement]


def main():
    global WORK
    bad = 0
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as WORK:
        for case in CASES + [timing_samples_the_copy_alone_and_free_as_on_chip] * ("--timing" in sys.argv[1:]):
            try:
                case()
                print(f"PASS  {case.__name__}")
            except Exception as e:
                bad += 1
                print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:900]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
