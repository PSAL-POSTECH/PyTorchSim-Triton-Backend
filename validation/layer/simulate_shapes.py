"""Time this suite's workloads in PyTorchSim's kernel bundle on --target with TOGSim exactly as validation/gemm does
(its runner, run here with section, name, T and S naming a workload: Qwen3-30B-A3B's decoder layer as one program,
section "layer", and each of its ops alone, section "op"); --ci times only the layers and the MoE ops of at most
CI_TOKENS tokens, the context S of a layer and the tokens T of an op. results.json holds the machine and per workload
the exit code, cycles and what it ran on; exit 1 if any failed."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("section", "name", "T", "S")
#: The maintainer's CI cap: the tokens a workload holds, a layer's context S and an op's T.
CI_TOKENS = 4096


def tokens(w):
    """The tokens a workload holds: a layer's context S (prefill's T is S, decode's is one token over S), an op's T."""
    return w["S"] if w["section"] == "layer" else w["T"]


def token_pairs(w):
    """What the pool is ordered by: the query-key pairs a layer's attention spans (T*S), an op's tokens T."""
    return w["T"] * w["S"] if w["section"] == "layer" else w["T"]


#: Qwen3-30B-A3B's experts, and how many of them a token takes.
EXPERTS, EXPERTS_PER_TOKEN = 128, 8
#: The time to simulate one expert's weights in each grouped matmul, in tokens of a prefill (0.2 s): gate_up's 128
#: experts take 380 s whether 128 tokens meet them or 1024, gmm_down's 200 s.
EXPERT_COST = {"gmm_gate_up": 15, "gmm_down": 7}


def work(w):
    """What the pool and the shards are planned by, the time a workload takes to simulate: the weights of the experts
    its tokens reach, which cost the same however many do, and its tokens, an op's a quarter of a layer's."""
    layer = w["section"] == "layer"
    expert = sum(EXPERT_COST.values()) if layer else EXPERT_COST.get(w["name"], 0)
    return min(EXPERTS, EXPERTS_PER_TOKEN * w["T"]) * expert + (w["T"] if layer else w["T"] // 4)


#: The ops --ci times beside the layers: the MoE ops, which the dense Qwen3-8B suite has no counterpart of.
CI_OPS = ("dispatch", "combine", "router_post", "gmm_gate_up", "gmm_down")


def under_cap(w):
    """Whether --ci times a workload: a layer or a MoE op (CI_OPS) of at most CI_TOKENS tokens."""
    return (w["section"] == "layer" or w["name"] in CI_OPS) and tokens(w) <= CI_TOKENS


def gemm_runner():
    """validation/gemm/simulate_shapes.py as a module of its own name, so it never shadows this file."""
    path = os.path.join(os.path.dirname(HERE), "gemm", "simulate_shapes.py")
    spec = importlib.util.spec_from_file_location("gemm_simulate_shapes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sim = gemm_runner()

if __name__ == "__main__":
    sys.exit(sim.main(here=HERE, keys=KEYS, doc=__doc__, rank=work, in_ci=under_cap))
