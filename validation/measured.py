#!/usr/bin/env python3
"""Refresh the measured v6e rows the validation reports compare against from a tpu-perf-archive checkout,
naming its commit on every row: python3 validation/measured.py ARCHIVE. The rows are also the workloads PyTorchSim
builds its kernel bundle for (validation/pytorchsim)."""
import argparse
import csv
import json
import os
import statistics
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE_REPO = "https://github.com/PSAL-POSTECH/tpu-perf-archive"
LOAD_PROGRAMS = ("max", "sum", "add1", "slice")

#: (the archive's table, the copy here, which of its rows are compared).
PICKS = (
    ("data/v6e/op/softmax/torchxla.csv", "vector/tpu_v6e_softmax_torchxla.csv",
     lambda r: "grid" in r["source"].split(";")),
    # The same softmax shapes as one fused Pallas kernel at each workload's block: what the vector report compares
    # softmax with (the torch_xla table stays the workload list).
    ("data/v6e/op/softmax/pallas.csv", "vector/tpu_v6e_softmax_pallas.csv", lambda r: r["source"] == "grid"),
    ("data/v6e/hw/load/torchxla.csv", "vector/tpu_v6e_load_torchxla.csv",
     lambda r: r["source"] == "series" and r["program"] in LOAD_PROGRAMS),
    ("data/v6e/kernel/attention/torchxla.csv", "attention/tpu_v6e_attention_torchxla.csv", lambda r: True),
    # The MoE router's top-8 of 128 under torch_xla (a full sort): the workload list, and a column of the report.
    ("data/v6e/op/topk/torchxla.csv", "vector/tpu_v6e_topk_torchxla.csv", lambda r: True),
    # PyTorchSim's topk rounds as one Pallas kernel at the bundle's block, a row on each lane as PyTorchSim lays
    # it out (what the report compares topk with) and a row across the lanes as the TPU would (a column beside).
    ("data/v6e/op/topk_block/pallas.csv", "vector/tpu_v6e_topk_pallas.csv",
     lambda r: r["variant"] in ("pallas_t_lanes", "pallas_e_lanes")),
    # Qwen3-30B-A3B's GEMMs (router, attention projections, an expert's two), gemm workloads beside the older table:
    # the error targets group them by their source.
    ("data/v6e/op/gemm/torchxla.csv", "gemm/tpu_v6e_qwen3moe_torchxla.csv",
     lambda r: r["run_id"] == "v6e/op/gemm/2026-10-20_torchxla_qwen3moe"),
    # Qwen3-30B-A3B's decoder layer as one program and each of its ops alone: the layer report's workloads.
    ("data/v6e/layer/qwen3moe_layer/torchxla.csv", "layer/tpu_v6e_qwen3moe_layer_torchxla.csv",
     lambda r: r["section"] in ("layer", "op")),
    # Qwen3-8B's decoder layer as one program and each of its ops alone: the qwen3_8b report's workloads.
    ("data/v6e/layer/qwen3_8b_layer/torchxla.csv", "qwen3_8b/tpu_v6e_qwen3_8b_layer_torchxla.csv",
     lambda r: r["section"] in ("layer", "op")),
)


#: vLLM TPU's ragged paged attention v3, one decode step over a paged KV cache: the archive's run and the copy here.
RPA3_RUN = "v6e/kernel/rpa_v3/2026-12-17_pallas_kv"
RPA3 = (f"runs/{RPA3_RUN}/rpa3/rows.jsonl", "attention/tpu_v6e_rpa3_kv.csv")
#: The most cached tokens a step reads, over its sequences, that is compared: 8 x 32768 takes a CI step past its limit.
RPA3_TOKENS = 128 * 1024
#: The same kernel's prefill step from an empty cache, at Llama-3.1-70B's heads: the archive's run and the copy here.
RPA3_PREFILL_RUN = "v6e/layer/llama3_layer/2026-12-23_jax_vllm"
RPA3_PREFILL = (f"runs/{RPA3_PREFILL_RUN}/rows.jsonl", "attention/tpu_v6e_rpa3_prefill.csv")
#: That run's decode step, over a cache of as many tokens: the copy here.
RPA3_DECODE = (RPA3_PREFILL[0], "attention/tpu_v6e_rpa3_decode.csv")
#: vLLM TPU's MLA v2 at Kimi-K2's attention, one sequence over an E4M3 cache: the archive's run and the copy here.
MLA_RUN = "v6e/kernel/mla_v2/2026-12-23_pallas_kimi"
MLA = (f"runs/{MLA_RUN}/mla/rows.jsonl", "attention/tpu_v6e_mla2.csv")
#: The points of that run that are compared: a decode step, and a prefill step of the last 128 tokens, at three contexts.
MLA_POINTS = ("mla:ci:d:1x256", "mla:k9:d:1x1024", "mla:k9:d:1x4096",
              "mla:k9:p:128x1024", "mla:k9:p:128x2048", "mla:k9:p:128x4096")
#: vLLM TPU's SparseMLA at DeepSeek-V4-Flash's attention, over an fp8 cache: the archive's run and the copy here.
SPARSE_MLA_RUN = "v6e/kernel/dsv4_attention/2026-12-23_pallas"
SPARSE_MLA = (f"runs/{SPARSE_MLA_RUN}", "attention/tpu_v6e_sparse_mla.csv")
#: The points of that run that are compared, each in the part of the run that names it: a decode step of 1, 8 and 64
#: sequences, and a prefill step of the last 128 tokens at three contexts.
SPARSE_MLA_POINTS = (("csa", "d:1x2048"), ("csa", "d:8x2048"), ("csa_one", "d:64x2048"),
                     ("csa_one", "p:128x512"), ("csa_one", "p:128x2048"), ("csa_one", "p:128x8192"))


def rpa3_rows(path):
    """The attention report's rows of the RPA v3 run at `path`: `kind` names the cache's type and the sequences, S the
    tokens of each, the time is the decode kernel's (its RPAd op, median of 9 steps), not the step's."""
    with open(path) as fh:
        points = [json.loads(line) for line in fh]
    rows = []
    for p in points:
        got, B, S, hq, hkv, d = p["variants"]["plain"], p["seqs"], p["kv_len"], p["hq"], p["hkv"], p["d"]
        if B * S > RPA3_TOKENS:
            continue
        op, us = next((o, v[1]) for o, v in got["ops_us"].items() if o.startswith("RPAd"))
        kv_bytes = {"bf16": 2, "e4m3": 1}[p["kv"]]
        rows.append({"device": "v6e", "framework": "pallas", "op": "attention", "run_id": RPA3_RUN,
                     "dtype_in": "bf16", "dtype_out": "bf16", "kind": f"rpa3_{p['kv']}_{B}seq", "Hq": hq, "Hkv": hkv,
                     "S": S, "latency_ns": round(us * 1000), "kernel": op, "kernel_us": us,
                     "step_us": got["median_us"], "flops": 4 * hq * d * S * B,
                     "bytes": B * d * (2 * 2 * hq + kv_bytes * 2 * hkv * S), "status": got["status"],
                     "trace": got["trace"]})
    return rows


def rpa3_step_rows(path, step):
    """The attention report's rows of the run at `path`, its prefill of a prompt of S tokens or its decode of one token
    over S: the time is the attention kernel's (the RPAm or RPAd op, median of the steps), not the module's, which also
    copies its operands' layouts."""
    with open(path) as fh:
        points = [json.loads(line) for line in fh]
    rows, hq, hkv, d = [], 64, 8, 128
    for p in points:
        if not p["point"].startswith(f"attn:70b:{step}:"):
            continue
        S = int(p["point"].split(":")[3])
        op, us = next((o, v[1]) for o, v in p["ops_us"].items() if o.startswith({"prefill": "RPAm", "decode": "RPAd"}[step]))
        kind, flops, size = {
            "prefill": ("rpa3_bf16_prefill", 4 * hq * d * S * (S + 1) // 2, 2 * d * S * (2 * hq + 2 * hkv)),
            "decode": ("rpa3_bf16_1seq", 4 * hq * d * S, 2 * d * (2 * hq + 2 * hkv * S))}[step]
        rows.append({"device": "v6e", "framework": "pallas", "op": "attention", "run_id": RPA3_PREFILL_RUN,
                     "dtype_in": "bf16", "dtype_out": "bf16", "kind": kind, "Hq": hq, "Hkv": hkv,
                     "S": S, "latency_ns": round(us * 1000), "kernel": op, "kernel_us": us, "step_us": p["median_us"],
                     "flops": flops, "bytes": size,
                     "status": p["status"], "trace": p["trace"]})
    return sorted(rows, key=lambda r: r["S"])


#: torchvision's ResNet-50 as XLA compiles it, inference in bf16: the archive's run and the copy here.
RESNET50_RUN = "v6e/model/resnet50/2026-12-23_jax_opt"
RESNET50 = (f"runs/{RESNET50_RUN}/jax/rn50_opt.csv", "resnet50/tpu_v6e_resnet50_jax.csv")
RESNET50_IMAGES = (1, 8)


def resnet50_rows(path):
    """The resnet50 report's rows of the run at `path`: the module's device time, median of 99 steps, at the batch sizes
    RESNET50_IMAGES, of the model as torchvision writes it (the run's `stock` cases)."""
    with open(path, newline="") as fh:
        got = {r["case"]: r for r in csv.DictReader(fh)}
    return [{"device": "v6e", "framework": "jax", "op": "resnet50", "run_id": RESNET50_RUN, "dtype_in": "bf16",
             "images": n, "latency_ns": round(float(got[f"stock_b{n}"]["device_us"]) * 1000)} for n in RESNET50_IMAGES]


#: What resnet50_on_chip_*, whose kernels have their tensors on chip, are compared with: the same model with its first
#: convolution and max pool as the Pallas kernels that PyTorchSim's Triton ones follow.
RESNET50_ON_CHIP_RUN = "v6e/model/resnet50/2026-12-31_pallas_stem_kernels"
RESNET50_ON_CHIP = (f"runs/{RESNET50_ON_CHIP_RUN}/jax/rn50_opt.jsonl", "resnet50/tpu_v6e_resnet50_on_chip_jax.csv")
RESNET50_ON_CHIP_IMAGES = (1,)


def resnet50_on_chip_rows(path):
    """The rows of resnet50_on_chip_* in the run at `path`: the time of the module's ops, medians of 99 steps, without
    its waits for copies between DRAM and the chip, as the report times each kernel alone (the run's `model` cases)."""
    with open(path) as fh:
        got = {r["case"]: r["ops_median_us"] for r in map(json.loads, fh)}
    return [{"device": "v6e", "framework": "jax", "op": "resnet50", "run_id": RESNET50_ON_CHIP_RUN, "dtype_in": "bf16",
             "images": n, "workload": f"resnet50_on_chip_{n}_bf16", "latency_ns": round(1000 * sum(
                 us for op, us in got[f"model_b{n}"].items() if not op.startswith(("%copy-start", "%copy-done"))))}
            for n in RESNET50_ON_CHIP_IMAGES]


#: The same module's ops, block by block of the network.
RESNET50_BLOCKS = (f"runs/{RESNET50_ON_CHIP_RUN}/blocks.csv", "resnet50/tpu_v6e_resnet50_on_chip_blocks_jax.csv")


def resnet50_block_rows(path):
    """The time of each block's ops in the table at `path`, of the pass resnet50_on_chip_rows reads, without their waits
    for copies. The archive leaves out slices as well, so the blocks' sum is a little below the module's time."""
    with open(path, newline="") as fh:
        return [{"device": "v6e", "framework": "jax", "op": "resnet50", "run_id": RESNET50_ON_CHIP_RUN, "dtype_in": "bf16",
                 "images": n, "workload": f"resnet50_on_chip_{n}_bf16", "block": r["block"],
                 "latency_ns": round(float(r["work_us"]) * 1000)}
                for r in csv.DictReader(fh) for n in RESNET50_ON_CHIP_IMAGES
                if r["case"] == f"model_b{n}" and r["pass"] == "jax"]


#: torchao's W8A8 Linears as XLA compiles them, written in jax op for op: the archive's run and the copy here.
W8A8_RUN = "v6e/op/gemm_int8/2026-11-13_jax_torchao"
W8A8 = (f"runs/{W8A8_RUN}/ao_bench.txt", "quant/tpu_v6e_w8a8_jax.csv")


def w8a8_rows(path):
    """The quant report's rows of the run at `path`: the module's device time of each W8A8 program, whose input and output
    are bf16. The bench prints its csv between a comment and the profiler's lines, so a row is a line of a shape family."""
    with open(path) as fh:
        lines = [x for x in fh if x.startswith(("family,", "probe,", "test,", "qwen3_8b,"))]
    return [{"device": "v6e", "framework": "jax", "op": "linear", "run_id": W8A8_RUN, "dtype_in": "bf16",
             "program": r["program"].removeprefix("ao_"), "M": r["M"], "K": r["K"], "N": r["N"],
             "latency_ns": round(float(r["module_us"]) * 1000)}
            for r in csv.DictReader(lines) if r["program"].startswith("ao_w8a8_")]


def mla_rows(path):
    """The attention report's rows of the MLA v2 run at `path`: S is the context after the step, whose last T tokens are the
    step's own, and the time is the attention kernel's (the MLA-d op of a decode, the MLA-m op of a prefill, median of the
    steps), not the module's, which also converts its operands' layouts and types."""
    with open(path) as fh:
        points = {p["point"]: p for p in map(json.loads, fh)}
    # The heads, the two parts of a token's KV, and what the cache holds for both.
    rows, h, d, r, held = [], 64, 512, 64, 640
    for name in MLA_POINTS:
        p = points[name]
        S, T, decode = p["kv_len"], p["q_len"], p["case"] == "d"
        op, us = next((o, v[1]) for o, v in p["ops_us"].items() if o.startswith("MLA-d-" if decode else "MLA-m-"))
        pairs = T * (S - T) + T * (T + 1) // 2      # (query token, key token), causal within the step
        rows.append({"device": "v6e", "framework": "pallas", "op": "attention", "run_id": MLA_RUN, "dtype_in": "e4m3",
                     "dtype_out": "e4m3", "kind": "mla2_e4m3_1seq" if decode else f"mla2_e4m3_prefill{T}", "Hq": h, "Hkv": 1,
                     "S": S, "latency_ns": round(us * 1000), "kernel": op, "kernel_us": us, "step_us": p["median_us"],
                     "flops": 2 * h * (2 * d + r) * pairs, "bytes": T * h * (2 * d + r) + (S + T) * held,
                     "status": p["status"], "trace": p["trace"]})
    return rows


#: vLLM TPU's gmm_v2 (tokamax) over routings of real requests, one chip of 8: the archive's run and the copy here.
GMM_RUN = "v6e/kernel/moe/2026-12-23_pallas_trace"
GMM = (f"runs/{GMM_RUN}", "moe/tpu_v6e_gmm_v2.csv")
#: The points of that run that are compared: (the part of the run, the matmul, the phase, the step's tokens).
GMM_POINTS = (("v4", "down", "decode", 512), ("v4", "gate_up", "decode", 64), ("kimi", "down", "prefill", 1024))


def gmm_rows(path):
    """The moe report's rows of the gmm_v2 run at `path`. A point was run over several steps' routings; the row is the one
    whose step time is the median, on the chip the run names, and the time is the kernel's op (median of 7 executions), not
    the step's."""
    rows = []
    for model, kind, phase, tokens in GMM_POINTS:
        with open(os.path.join(path, f"gmm_{model}", "rows.jsonl")) as fh:
            p = next(q for q in map(json.loads, fh) if q["point"] == f"gmm:{model}:{kind}:{phase}:{tokens}")
        timed = sorted((s for s in p["samples"] if "median_us" in s), key=lambda s: s["median_us"])
        got = timed[len(timed) // 2]
        op, us = next((o, v[1]) for o, v in got["ops_us"].items() if o.startswith("gmm_v2-"))
        rows.append({"device": "v6e", "framework": "pallas", "op": "gmm_v2", "run_id": GMM_RUN, "dtype_in": "bf16",
                     "kind": kind, "llm": model, "phase": phase, "tokens": tokens,
                     "rows": got["chip_rows"][got["chip"]], "experts": got["active_experts"], "layer": got["layer"],
                     "latency_ns": round(us * 1000), "kernel": op, "status": p["status"]})
    return rows


def sparse_mla_rows(path):
    """The attention report's rows of the SparseMLA run at `path`: S is the context after the step, and the time is the
    SparseMLA kernel's, one call for every 64 tokens, not the step's, which also gathers the entries. A call's is the median
    of its executions in the first of the point's three samples -- nine of them up to 8 tokens, one or two from 64 on -- since
    the trace of a later sample may lack a call. The kernel attends to all 512 entries gathered for a token, whatever the
    context."""
    # The heads and their dims, the entries of a token, and what one takes: 512 bytes with its scales, 128 bf16 dims.
    rows, h, d, entries, held = [], 64, 512, 512, 512 + 2 * 128
    for part, name in SPARSE_MLA_POINTS:
        with open(os.path.join(path, part, "rows.jsonl")) as fh:
            p = next(q for q in map(json.loads, fh) if q["point"] == f"csa:{name}")
        calls = {o: v[1] for o, v in sorted(p["samples"][0]["ops_us"].items()) if o.startswith("SparseMLA-")}
        T, us = p["seqs"] * p["q_len"], round(sum(calls.values()), 3)
        assert len(calls) == -(-T // 64), f"{name}: {len(calls)} calls for {T} tokens"
        rows.append({"device": "v6e", "framework": "pallas", "op": "attention", "run_id": SPARSE_MLA_RUN, "dtype_in": "bf16",
                     "dtype_out": "bf16", "kind": "sparsemla_e4m3_" + (f"{T}seq" if p["case"] == "d" else f"prefill{T}"),
                     "Hq": h, "Hkv": 1, "S": p["kv_len"], "latency_ns": round(us * 1000), "kernel": " + ".join(calls),
                     "kernel_us": us, "flops": 4 * h * d * entries * T, "bytes": T * (entries * held + 3 * 2 * h * d),
                     "status": p["status"]})
    return rows


#: Llama-3.1-70B's decoder layer as vLLM TPU writes it, and pieces of it alone: the steps of RPA3_PREFILL_RUN, and the copy here.
LLAMA31 = (f"runs/{RPA3_PREFILL_RUN}/steps.jsonl", "llama31_70b/tpu_v6e_llama31_70b_layer_jax.csv")
#: A workload's (section, name, T, S) and the program of the run it is compared with. The measured prefill copies q, k and v's
#: weights to another layout; the layer without these copies is set against the same step. A decode's T is its bucket of 16.
LLAMA31_PROGRAMS = (
    [("layer", name, S, S, f"layer:70b:prefill:{S}:vllm") for name in ("prefill", "prefill_weight_copies")
     for S in (128, 256, 512, 1024, 2048, 4096)]
    + [("layer", "decode", 16, 1024, "layer:70b:decode:1024:vllm"),
       ("op", "q_proj", 1024, 0, "op:70b:q_proj:1024"), ("op", "k_proj", 1024, 0, "op:70b:k_proj:1024"),
       ("op", "attn_prefill", 1024, 1024, "attn:70b:prefill:1024:vllm")])
#: o_proj of T tokens as the layer has it: the time of its kernel in the measured prefill, us, median of the 59 steps (the op
#: of rows.jsonl's `ops_us` that reads its weight).
LLAMA31_O_PROJ = {128: 88.412, 1024: 177.411}


def llama31_rows(path):
    """The llama31_70b report's rows of the steps at `path`. Steps that follow one another at once slow down in that run (its
    README), so the time is the median of the steps within 5 % of the fastest, and `steps` says how many those are."""
    with open(path) as fh:
        steps = {p["point"]: p["step_us"] for p in map(json.loads, fh) if p["pass"] == "final"}
    timed = [(w, [t for t in steps[point] if t <= 1.05 * min(steps[point])], len(steps[point]))
             for *w, point in LLAMA31_PROGRAMS]
    timed += [(("op", "o_proj", T, 0), [us] * 59, 59) for T, us in LLAMA31_O_PROJ.items()]
    return [{"device": "v6e", "framework": "jax", "op": "llama3_layer", "run_id": RPA3_PREFILL_RUN, "dtype_in": "bf16",
             "section": section, "name": name, "T": T, "S": S, "latency_ns": round(statistics.median(us) * 1000),
             "steps": f"{len(us)} of {n}"} for (section, name, T, S), us, n in timed]


#: What one of 8 tensor-parallel chips computes of Llama 4 Maverick's decoder layers, as vLLM TPU writes them: a run's
#: steps, and the copy here.
MAVERICK_RUN = "v6e/layer/llama4_maverick_layer/2027-01-02_jax_vllm"
MAVERICK = (f"runs/{MAVERICK_RUN}/steps.jsonl", "llama4_maverick/tpu_v6e_llama4_maverick_layer_jax.csv")
#: The steps of each kind of layer that are workloads: (step, T, S). A decode's T is its bucket of 16.
MAVERICK_STEPS = [("decode", 16, 1024), ("prefill", 128, 128), ("prefill", 512, 512), ("prefill", 1024, 1024)]


def maverick_rows(path):
    """The llama4_maverick report's rows of the steps at `path`: the median of those that follow a pause of 20 ms."""
    with open(path) as fh:
        steps = {p["point"]: p["step_us"] for p in map(json.loads, fh) if p["mode"] == "rest"}
    timed = [(f"{layer}_{step}", T, S, steps[f"layer:{layer}:{step}:{S}:vllm"])
             for layer in ("dense", "moe", "nope") for step, T, S in MAVERICK_STEPS]
    return [{"device": "v6e", "framework": "jax", "op": "llama4_maverick_layer", "run_id": MAVERICK_RUN,
             "dtype_in": "bf16", "section": "layer", "name": name, "T": T, "S": S,
             "latency_ns": round(statistics.median(us) * 1000), "steps": len(us)} for name, T, S, us in timed]


def copy_archive(archive):
    """Copy each table's compared rows out of the checkout at `archive`, naming its commit."""
    commit = subprocess.check_output(["git", "-C", archive, "rev-parse", "--short=7", "HEAD"], text=True).strip()
    for src, dst, keep in PICKS:
        with open(os.path.join(archive, src), newline="") as fh:
            rd = csv.DictReader(fh)
            rows = [dict(r, archive_repo=ARCHIVE_REPO, archive_commit=commit) for r in rd if keep(r)]
            cols = rd.fieldnames + ["archive_repo", "archive_commit"]
        write(rows, cols, src, commit, dst)
    for (src, dst), read in ((RPA3, rpa3_rows), (RPA3_PREFILL, lambda p: rpa3_step_rows(p, "prefill")),
                             (RPA3_DECODE, lambda p: rpa3_step_rows(p, "decode")), (RESNET50, resnet50_rows),
                             (RESNET50_ON_CHIP, resnet50_on_chip_rows),
                             (RESNET50_BLOCKS, resnet50_block_rows), (W8A8, w8a8_rows), (MLA, mla_rows),
                             (SPARSE_MLA, sparse_mla_rows), (GMM, gmm_rows), (LLAMA31, llama31_rows),
                             (MAVERICK, maverick_rows)):
        rows = [dict(r, archive_repo=ARCHIVE_REPO, archive_commit=commit) for r in read(os.path.join(archive, src))]
        write(rows, list(rows[0]), src, commit, dst)


def write(rows, cols, src, commit, dst):
    """The table `dst` here from `rows` of the archive's `src`."""
    with open(os.path.join(HERE, dst), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows of {src} at {commit} -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", help="a tpu-perf-archive checkout")
    copy_archive(ap.parse_args().archive)
