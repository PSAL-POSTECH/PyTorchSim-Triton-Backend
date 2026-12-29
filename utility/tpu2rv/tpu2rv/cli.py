"""tpu2rv check LISTING...          which listings can be translated, and what stops the others
tpu2rv build LISTING -o DIR       its compute tiles as RISC-V programs, its transfers as a TOG
tpu2rv run DIR...                 the tiles' cycles on gem5 and values on QEMU, then the whole kernel's cycles on TOGSim

A listing is libtpu's *final_bundles.txt. Tiles of the same code are built and run once: DIR/tiles/N has kernel.S; timing.elf
(gem5: the tile twice, the second is the warm one); values.elf with in.raw and expected.raw (what the listing itself has in
the scratchpad before and after the tile, on numpy, from random operands). DIR/tog has the TOG. DIR/report.json has it all."""
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

from pytorchsim_triton_compiler.contract import target

from . import data, emulate, lower, order, tiles, tog, trace

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_IMAGE = os.path.join(HERE, "runtime", "in_image.sh")
PERIOD, MHZ = 571, 1751             # gem5's ticks a cycle; the machine's clock
BYTES = {"bf16": 2, "f32": 4, "s32": 4, "u32": 4, "s8": 1, "u8": 1}


def scalars(path):
    """{operand: its integers} of a JSON file: what the kernel reads its loops and addresses from."""
    if not path:
        return None
    with open(path) as fh:
        return {int(k): v for k, v in json.load(fh).items()}


def read(path, given=None):
    listing = trace.Listing(path, given)
    cut = tiles.cut(listing.ops())
    return listing, cut, *tiles.tiles(cut)


def check(paths, given=None):
    good = 0
    for p in paths:
        try:
            listing, _, steps, codes = read(p, given)
            for t in codes:
                lower.translate(t, None)
            n = collections.Counter(s[0] for s in steps)
            said, good = f"yes  {listing.ran} bundles run, {n['tile']} tiles of {len(codes)} codes, {n['dma']} transfers", good + 1
        except trace.Untranslated as e:
            said = f"no   {e}"
        print(f"{said}  {os.path.basename(p)}", flush=True)
    print(f"{good} of {len(paths)} can be translated")
    return 0


def operands(listing, seed, path=None):
    """bf16 normals of deviation 1/4 in every bf16 operand, as bytes."""
    rng, out = np.random.default_rng(seed), {}
    for i, (kind, dims) in sorted(listing.operand_shape.items()):
        n = int(np.prod(dims)) * BYTES[kind]
        out[i] = data.bf16(rng.standard_normal(n // 2, np.float32) * 0.25).view(np.uint8).copy() if kind == "bf16" else np.zeros(n, np.uint8)
    if path:
        with np.load(path) as given:
            out.update({int(k): given[k].copy() for k in given.files})
    for i, j in listing.alias.items():
        out[i] = out[j]
    return out


def scratchpad(emulator, step, words, after):
    """What the words of a tile hold, through the names of the step that runs it."""
    _, _, where, into, outof = step
    out = []
    for a, first, n in words:
        if a == "live":
            values = np.concatenate([emulator.val[v] for v in (into + outof if after else into)])
            out.append(values[first:first + n])
        else:
            name, low = where[a]
            out.append(emulator.words(name, low + first + n)[low + first:low + first + n])
    return b"".join(x.astype(np.uint32).tobytes() for x in out)


def build(a):
    if os.path.isdir(a.out) and os.listdir(a.out):
        raise SystemExit(f"{a.out} is not empty")
    listing, cut, steps, codes = read(a.listing, scalars(a.scalars))
    with tempfile.NamedTemporaryFile("r", suffix=".yml") as fh:         # as PTB gives it to QEMU and gem5
        target.load(target.resolve(a.machine)).write_model_yaml(fh.name)
        machine, text = order.machine(fh.name), open(fh.name).read()
    made = []
    for t in codes:
        made.append(lower.translate(t, machine, a.registers, a.order, a.hoist, not a.one_each, a.zvfbfa, a.reload_early, a.bases, a.bf16_units, a.f32_mxu))

    def put(name, what, mode="w"):
        path = os.path.join(a.out, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, mode) as fh:
            fh.write(what)
    hbm = operands(listing, a.seed, a.inputs)
    bytes_ = [hbm[i].size if i in hbm else 32 for i in range(max(hbm) + 1)]     # by the number of the operand
    emulator, first = emulate.Emulator(hbm), {t.first: t for t in codes}
    for i in range(0 if a.one_each else max(first) + 1):         # as far as the last code that is new
        kind, x = cut[i]
        if i in first:
            put(f"tiles/{first[i].number}/in.raw", scratchpad(emulator, steps[i], first[i].reads, False), "wb")
        if kind == "tile":
            emulator.run(x, {v for s in steps[i:] if s[0] == "tile" for v in (s[3] if s is not steps[i] else s[3] + s[4])})
        elif kind == "dma":
            emulator.transfer(x.info)
        if i in first:
            put(f"tiles/{first[i].number}/expected.raw", scratchpad(emulator, steps[i], first[i].writes, True), "wb")
    for t, (asm, header, _) in zip(codes, made):
        put(f"tiles/{t.number}/kernel.S", asm)
        put(f"tiles/{t.number}/kernel.S.h", header)
    put("machine.yml", re.sub(r"(?m)^(isa: \S+)", r"\1_zvfbfa", text) if a.zvfbfa else text)
    counts = tog.write(os.path.join(a.out, "tog"), os.path.basename(a.listing), steps, len(codes), bytes_)
    times = collections.Counter(s[1] for s in steps if s[0] == "tile")
    report = {"listing": os.path.basename(a.listing), "order": a.order, "registers": a.registers, "one_each": a.one_each, "zvfbfa": a.zvfbfa, "bundles_run": listing.ran, "tog": counts,
              "tiles": [{"times": times[t.number], **m[2]} for t, m in zip(codes, made)]}
    put("report.json", json.dumps(report, indent=1))
    image("link", [a.out])
    print(f"{a.out}: {listing.ran} bundles run, {counts['tiles']} tiles of {len(codes)} codes, {counts['loads']} loads, {counts['stores']} stores")
    return 0


def image(what, dirs):
    if subprocess.run(["sh", IN_IMAGE, what] + [os.path.abspath(d) for d in dirs]).returncode:
        raise SystemExit(f"{what} failed: see the {what}.log files in {', '.join(dirs)}")


def tile_result(d):
    with open(os.path.join(d, "gem5/stats.txt")) as fh:
        w = fh.read().split("Begin Simulation Statistics")[1:]
    cold, warm = (int(re.search(r"^simTicks\s+(\d+)", x, re.M)[1]) // PERIOD for x in w[:2])
    if not os.path.exists(os.path.join(d, "expected.raw")):              # --one-each
        return {"cycles": warm, "cycles_cold": cold, "words": 0, "words_wrong": 0}
    got, want = (np.fromfile(os.path.join(d, n), np.uint32) for n in ("out.raw", "expected.raw"))
    if got.size != want.size:
        raise SystemExit(f"{d}: {got.size} words out, {want.size} expected: see run.log")
    return {"cycles": warm, "cycles_cold": cold, "words": int(want.size), "words_wrong": wrong(got, want)}


def wrong(got, want):
    """Words that differ by more than rounding: a word is two bf16 or one f32, and counts if it is right as either.

    Rounding is one bf16 step, or 1e-6 of the largest value: the order of single-precision sums, seen in a sum near zero."""
    near = lambda x, y, step: step | (np.abs(x - y) <= 1e-6 * np.nanmax(np.abs(np.where(np.isfinite(y), y, 0)), initial=0))
    with np.errstate(all="ignore"):
        g, w = got.view(np.uint16), want.view(np.uint16)
        half = near(data.f32(g), data.f32(w), np.abs(g.astype(int) - w.astype(int)) <= 1).reshape(-1, 2).all(1)
        x, y = got.view(np.float32), want.view(np.float32)
        full = near(x, y, np.abs(x - y) <= 1e-5 * np.abs(y))
    return int((~(half | full | (got == want))).sum())


def run(a):
    image("run", a.dirs)
    reports, bad = {}, 0
    for d in a.dirs:
        with open(os.path.join(d, "report.json")) as fh:
            r = reports[d] = json.load(fh)
        for i, t in enumerate(r["tiles"]):
            t.update(tile_result(os.path.join(d, "tiles", str(i))))
        with open(os.path.join(d, "tog/cycles.tsv"), "w") as fh:
            fh.writelines(f"{t['cycles']}\t0\n" for t in r["tiles"])
    image("tog", a.dirs)
    for d, r in reports.items():
        with open(os.path.join(d, "tog/tog.log")) as fh:
            r["cycles"] = int(re.search(r"Total execution cycles\D*(\d+)", fh.read())[1])
        r["compute_cycles"] = sum(t["times"] * t["cycles"] for t in r["tiles"])
        r["words_wrong"] = sum(t["words_wrong"] for t in r["tiles"])
        bad += r["words_wrong"]
        with open(os.path.join(d, "report.json"), "w") as fh:
            json.dump(r, fh, indent=1)
        print(f"{os.path.basename(os.path.abspath(d))}: e2e {r['cycles']} cycles ({r['cycles'] / MHZ:.3f} us at {MHZ} MHz; TOGSim, with DMA), "
              f"compute {r['compute_cycles']} (gem5, no DMA): " + " + ".join(f"{t['times']} x {t['cycles']}" for t in r["tiles"])
              + f"; {r['words_wrong']} of {sum(t['words'] for t in r['tiles'])} words wrong", flush=True)
    return bad > 0


def main():
    p = argparse.ArgumentParser(prog="tpu2rv", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)
    c = s.add_parser("check")
    c.add_argument("listing", nargs="+")
    c.add_argument("--scalars", metavar="JSON", help="{operand: [integers]} of the operands the kernel's scalars read")
    b = s.add_parser("build")
    b.add_argument("listing")
    b.add_argument("-o", "--out", required=True)
    b.add_argument("--order", choices=("tpu", "ours"), default="tpu", help="the listing's order, or a list schedule for our core")
    b.add_argument("--registers", type=int, default=32)
    b.add_argument("--hoist", type=int, default=6, metavar="N", help="compute an address N memory instructions ahead (0..7)")
    b.add_argument("--machine", default="tpuv6e", help="a machine of TOGSim's configs/, or a file (default: tpuv6e)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--scalars", metavar="JSON", help="as for check")
    b.add_argument("--inputs", metavar="NPZ", help="{operand: its bytes in HBM}, instead of random bf16")
    b.add_argument("--reload-early", type=int, default=0, metavar="N", help="bring a value back to its register up to N vector instructions before its reader")
    b.add_argument("--bases", action="store_true", help="keep the 4 KB pieces of the scratchpad in s0..s11 and make an address from them")
    b.add_argument("--bf16-units", action="store_true", help="the exponential unit and the lane sum take and give a register of bf16 as it is")
    b.add_argument("--f32-mxu", action="store_true", help="the matrix unit takes f32 inputs (machine: tpu_mxu_single_inputs 1)")
    b.add_argument("--one-each", action="store_true", help="one instruction for each TPU operation our core has none for: time only, wrong values")
    b.add_argument("--zvfbfa", action="store_true", help="the core has bf16 add, subtract, multiply and maximum: needs SIMULATORS, a gem5 and a QEMU that have them")
    s.add_parser("run").add_argument("dirs", nargs="+")
    a = p.parse_args()
    try:
        return {"check": lambda: check(a.listing, scalars(a.scalars)), "build": lambda: build(a), "run": lambda: run(a)}[a.do]()
    except trace.Untranslated as e:
        print(f"cannot be translated: {e}", file=sys.stderr)
        return 1
