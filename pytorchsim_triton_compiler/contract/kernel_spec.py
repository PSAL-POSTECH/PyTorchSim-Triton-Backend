"""What a kernel file must declare."""
import math

from . import placement as placements
from .kernel_object import ITEMSIZE
from dataclasses import dataclass, field
from typing import Callable

IN = "in"
OUT = "out"
INOUT = "inout"

OFFSET_INDEX_BITS = 32
"""The premise, not verified: every index a kernel computes at this width fits in it, as the frontend
indexes at i32 only when every size does. The compiler marks such index arithmetic nsw."""

def is_read(arg):
    return arg.role in (IN, INOUT)


def is_written(arg):
    return arg.role in (OUT, INOUT)


@dataclass
class Arg:
    """One kernel argument that is backed by memory (a tensor)."""
    name: str
    role: str
    dtype: str
    shape: tuple

    @property
    def numel(self):
        return math.prod(self.shape)

    @property
    def nbytes(self):
        return self.numel * ITEMSIZE[self.dtype]


DMA, COPY, FREE = "dma", "copy", "free"
"""How a resident's use is charged: moved from or to DRAM as if it were not resident; copied inside each lane
between the resident and the kernel's tile, no DMA; the DMA left out of the TOG and nothing charged (a bound:
the binary still moves it)."""


@dataclass(frozen=True)
class Resident:
    """One use of a tensor the graph keeps in the scratchpad across kernels: argument `arg` (its spec.args
    index) read (IN) or written (OUT), charged by `cost`, held by `placement` (contract/placement: [[extent,
    stride], ...] over the flat storage, lane axis first), which a COPY needs. Its address is the launch's."""
    arg: int
    dir: str
    cost: str
    placement: tuple = None


def _residents(spec):
    """`spec.residents` as Residents, each (argument, direction) once, then FREE for each direction of each
    `on_chip` argument; ValueError by name for what states no resident."""
    def refuse(why):
        raise ValueError(f"KernelSpec.residents: {why}: {spec.name}")
    out, regions = [], {}
    for r in spec.residents:
        r = Resident(**r) if isinstance(r, dict) else r
        if not isinstance(r, Resident) or not isinstance(r.arg, int) or not 0 <= r.arg < len(spec.args):
            refuse(f"{r!r} names no argument by its index into args")
        a = spec.args[r.arg]
        if r.cost not in (DMA, COPY, FREE) or not {IN: is_read, OUT: is_written}.get(r.dir, lambda _: False)(a):
            refuse(f"argument {r.arg} ({a.role}) has no use dir={r.dir!r} cost={r.cost!r}")
        if r.placement is None and r.cost == COPY:
            refuse(f"the copy of argument {r.arg} has no placement")
        placement = None if r.placement is None else placements.check(r.placement, a.numel)
        if r.cost == COPY and regions.setdefault(r.arg, placement) != placement:
            refuse(f"argument {r.arg} is one region of each bank, stated at two placements")
        out.append(Resident(r.arg, r.dir, r.cost, placement))
    out += [r for i in spec.on_chip for d, has in ((IN, is_read), (OUT, is_written)) if has(spec.args[i])
            for r in [Resident(i, d, FREE)] if r not in out]
    if len({(r.arg, r.dir) for r in out}) != len(out):
        refuse("an (argument, direction) is stated twice (on_chip states every direction of its arguments)")
    held = {r.arg for r in out if r.cost != DMA} & (set(spec.prefetch) | set(spec.graph_prefetch or ()))
    if held:
        refuse(f"arguments {sorted(held)} are resident and prefetched")
    return tuple(out)


@dataclass
class KernelSpec:
    name: str
    kernel: Callable
    signature: dict
    constexprs: dict
    args: list
    grid: tuple
    reference: Callable
    make_inputs: Callable
    rtol: float = 1e-4
    atol: float = 1e-4
    expect: str = "pass"
    expect_why: str = ""
    expect_ir: dict = field(default_factory=dict)
    expect_ir_on: dict = field(default_factory=dict)
    expect_stage: str = ""
    expect_stop: object = None
    parallel_axes: tuple = ()
    extra: dict = field(default_factory=dict)
    grid_rule: bool = True
    """The kernel follows the grid rule (an axis covers its numel in tile steps), so the compile reads each
    axis's program-id bound from the IR; False keeps `grid` as the bound the compile assumes."""
    ttir: str = ""
    """A path to the Triton IR the frontend starts from, when the kernel was already traced by a Triton
    that called this backend (triton_extension); "" runs `kernel` through the Triton frontend."""
    graph_prefetch: object = None
    """The arguments (spec.args indices) this kernel's copy node holds, its graph prefetching them: () none,
    the prefetch being elsewhere in the graph; None, the compiler's own choice in the kernel."""
    on_chip: tuple = ()
    """The arguments (spec.args indices) the graph keeps in the scratchpad across kernels: an input a kernel
    before this one left there, an output left for a later one. The TOG moves none of them; the binary does."""
    num_stages: object = None
    """Triton's num_stages of the kernel: how many trips ahead a loop's loads run (passes/transforms/
    pipeline_loads); a loop's own tl.range(..., num_stages=) stands over it. None: unsaid, the pass's DEFAULT."""
    prefetch: tuple = ()
    """The inputs (spec.args indices) the graph copies into the scratchpad ahead of this kernel, beside the
    kernels before it: each a copy node, which the TOG reads instead of moving it. The binary still moves it."""
    residents: tuple = ()
    """The uses of tensors the graph keeps in the scratchpad, a Resident (or its fields as a dict) per argument and
    direction. `on_chip` is the shorthand for FREE in every direction, and joins them here."""
    noalias: tuple = ()
    """The arguments (spec.args indices) whose memory no other argument's meets, as LLVM's noalias argument or C's
    restrict say it: what goes through one is touched through no other. The compiler may order the accesses of two
    arguments one of which is listed as apart (the generic unit scheduler's may_alias); the launch refuses a
    placement that lays such an argument over another (codegen/wrapper.py). () -- the default -- promises
    nothing: any two arguments may be the same memory."""
    fp_fusion: bool = True
    """Whether a float multiply and an add of its product may be one fused multiply-add, as Triton's
    enable_fp_fusion allows by default; a machine whose vector unit has none (build.FMA_KEY) fuses nothing."""

    def __post_init__(self):
        if not self.parallel_axes:
            self.parallel_axes = ("x", "y", "z")[:max(1, len(self.grid))]
        bad = [a for a in self.parallel_axes if a not in ("x", "y", "z")]
        if bad or len(set(self.parallel_axes)) != len(self.parallel_axes):
            raise ValueError(
                f"KernelSpec.parallel_axes is a set of distinct 'x'/'y'/'z', "
                f"outermost first; got {self.parallel_axes!r}")
        if self.graph_prefetch is not None:
            got = tuple(self.graph_prefetch)
            ok = all(isinstance(a, int) and 0 <= a < len(self.args) for a in got)
            if not ok or len(set(got)) != len(got):
                raise ValueError(f"KernelSpec.graph_prefetch is None or distinct indices into args, not "
                                 f"{self.graph_prefetch!r}: {self.name}")
            self.graph_prefetch = got
        got = tuple(self.on_chip)
        if not all(isinstance(a, int) and 0 <= a < len(self.args) for a in got) or len(set(got)) != len(got):
            raise ValueError(f"KernelSpec.on_chip is distinct indices into args, not {self.on_chip!r}: {self.name}")
        self.on_chip = got
        got = tuple(self.prefetch)
        if (not all(isinstance(a, int) and 0 <= a < len(self.args) and self.args[a].role == IN for a in got)
                or len(set(got)) != len(got) or set(got) & (set(self.on_chip) | set(self.graph_prefetch or ()))):
            raise ValueError(f"KernelSpec.prefetch is distinct indices of inputs, none on_chip, not "
                             f"{self.prefetch!r}: {self.name}")
        self.prefetch = got
        self.residents = _residents(self)
        got = tuple(self.noalias)
        if not all(isinstance(a, int) and 0 <= a < len(self.args) for a in got) or len(set(got)) != len(got):
            raise ValueError(f"KernelSpec.noalias is distinct indices into args, not {self.noalias!r}: {self.name}")
        self.noalias = got
        if self.expect not in ("pass", "refuse", "blocked", "open"):
            raise ValueError(
                "KernelSpec.expect is 'pass', 'refuse', 'blocked' or 'open', "
                "not %r" % self.expect)
        if self.expect_stage not in ("", "togcheck", "timing"):
            raise ValueError(
                "KernelSpec.expect_stage names the stage whose run is what this file pins: "
                "'togcheck' or 'timing', not %r" % self.expect_stage)
        if self.expect != "pass" and not self.expect_why:
            raise ValueError(
                "a kernel that is not expected to pass has to say why "
                "(expect_why): %s" % self.name)
        from .stop import Stop
        if (self.expect == "pass") != (self.expect_stop is None):
            raise ValueError(
                "a refuse, blocked or open kernel says where it stops and why (expect_stop, a "
                "contract.stop.Stop), and a passing one does not: %s" % self.name)
        if self.expect_stop is not None and not isinstance(self.expect_stop, Stop):
            raise ValueError("KernelSpec.expect_stop is a contract.stop.Stop: %s" % self.name)
        if not all(isinstance(m, str) and isinstance(files, dict)
                   and all(isinstance(c, dict) for c in files.values())
                   for m, files in self.expect_ir_on.items()):
            raise ValueError("KernelSpec.expect_ir_on maps a machine's name to expect_ir's "
                             "{artifact: {key: count}}: %s" % self.name)

    def expect_ir_for(self, machine_name):
        """expect_ir with expect_ir_on[machine_name]'s counts laid over it, key by key."""
        out = {f: dict(c) for f, c in (self.expect_ir or {}).items()}
        for f, counts in self.expect_ir_on.get(machine_name, {}).items():
            out.setdefault(f, {}).update(counts)
        return out

    def inputs(self):
        return [a for a in self.args if is_read(a)]

    def outputs(self):
        return [a for a in self.args if is_written(a)]

    def left_out(self):
        """The (argument, direction) pairs whose transfers the TOG leaves out: the FREE residents', and both
        directions of what on_chip and prefetch name."""
        return ({(a, d) for a in self.on_chip + self.prefetch for d in (IN, OUT)}
                | {(r.arg, r.dir) for r in self.residents if r.cost == FREE})


JSON_FIELDS = ("name", "signature", "args", "grid", "grid_rule", "graph_prefetch", "on_chip", "prefetch", "residents",
               "parallel_axes", "extra", "noalias", "num_stages")
"""What a JSON spec carries: what the pipeline reads of a kernel that the Triton IR does not hold --
the signature's names and types, each tensor's role, dtype and shape, the grid, the rule, the
prefetch, the arguments the graph keeps on chip, copies ahead or holds resident, those declared apart (noalias), and the Triton num_stages.
No kernel, reference or inputs:
a JSON spec is compiled, not checked."""


_TTIR_TOKEN = {"f64": "fp64", "f32": "fp32", "f16": "fp16", "bf16": "bf16", "f8E4M3FN": "fp8e4nv", "f8E5M2": "fp8e5",
               "i64": "i64", "i32": "i32", "i16": "i16", "i8": "i8", "i1": "i1"}
_TTIR_DTYPE = {"fp64": "float64", "fp32": "float32", "fp16": "float16", "bf16": "bfloat16", "fp8e4nv": "float8_e4m3fn",
               "fp8e5": "float8_e5m2", "i64": "int64", "i32": "int32", "i16": "int16", "i8": "int8", "i1": "bool"}


def signature_from_ttir(ttir):
    """(name, signature) of the Triton IR file `ttir`'s kernel: its function's symbol and each parameter's
    Triton type token by name, in order. A constexpr is no parameter of it, and no kernel parameter."""
    import re
    with open(ttir) as f:
        head = next((line for line in f if "tt.func" in line), None)
    if head is None:
        raise ValueError(f"{ttir} holds no tt.func")
    name = re.search(r"@(\w+)\(", head).group(1)
    signature = {}
    for m in re.finditer(r"%(\w+): (?:!tt\.ptr<(\w+)>|(\w+))", head):
        elem, scalar = m.group(2), m.group(3)
        token = _TTIR_TOKEN.get(elem or scalar)
        if token is None:
            raise ValueError(f"{ttir}: parameter {m.group(1)} has the type {elem or scalar}, which has no Triton token")
        signature[m.group(1)] = ("*" + token) if elem else token
    return name, signature


def spec_from_json(text, ttir=""):
    """A KernelSpec from JSON_FIELDS' JSON; `ttir` is the path of the Triton IR it compiles. A spec that
    leaves out `name`, `signature` or an argument's `name` and `dtype` has them read off the IR's function."""
    import json
    got = json.loads(text)
    unknown = sorted(set(got) - set(JSON_FIELDS))
    if unknown:
        raise ValueError(f"a JSON spec holds {', '.join(JSON_FIELDS)}, not {', '.join(unknown)}")
    if not got.get("name") or not got.get("signature"):
        name, signature = signature_from_ttir(ttir)
        got["name"] = got.get("name") or name
        got["signature"] = got.get("signature") or signature
    pointers = [(n, _TTIR_DTYPE[t[1:]]) for n, t in got["signature"].items() if t.startswith("*")]
    wanted = got.pop("args")
    if len(wanted) != len(pointers):
        raise ValueError(f"{got['name']}: the spec states {len(wanted)} tensors, its kernel takes {len(pointers)}")
    args = [Arg(a.get("name") or n, a["role"], a.get("dtype") or d, tuple(a["shape"]))
            for a, (n, d) in zip(wanted, pointers)]
    got["grid"] = tuple(got["grid"])
    if got.get("parallel_axes") is not None:
        got["parallel_axes"] = tuple(got["parallel_axes"])
    return KernelSpec(kernel=None, constexprs={}, args=args, reference=None, make_inputs=None,
                      ttir=ttir, **got)


def load_spec(path):
    """Import a kernel file and return its SPEC; a `.json` file is a JSON spec, compiled from the
    Triton IR beside it (`<name>.ttir`)."""
    import importlib.util
    import os
    if path.endswith(".json"):
        with open(path) as f:
            return spec_from_json(f.read(), os.path.splitext(os.path.abspath(path))[0] + ".ttir")

    spec_mod = importlib.util.spec_from_file_location(
        "pytorchsim_kernel_" + os.path.basename(path).replace(".", "_"), path)
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    if not hasattr(mod, "SPEC"):
        raise SystemExit(f"{path}: kernel file must define a module-level SPEC (KernelSpec)")
    return mod.SPEC
