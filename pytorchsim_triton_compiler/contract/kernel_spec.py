"""What a kernel file must declare."""
import math

from .kernel_object import ITEMSIZE
from .scratchpad import row_major_strides, scratchpad_layout
from dataclasses import dataclass, field
from typing import Callable

IN = "in"
OUT = "out"
INOUT = "inout"

DRAM = "dram"
SCRATCHPAD = "scratchpad"

OFFSET_INDEX_BITS = 32
"""The premise, not verified: every index a kernel computes at this width fits in it, as the frontend
indexes at i32 only when every size does. The compiler marks such index arithmetic nsw."""

def is_read(arg):
    return arg.role in (IN, INOUT)


def is_written(arg):
    return arg.role in (OUT, INOUT)


@dataclass
class Arg:
    """One kernel argument that is backed by memory (a tensor): `shape` counts the elements of its storage. `memory` is
    where the graph has the tensor, DRAM or SCRATCHPAD; `sizes` and `strides` are the tensor's own, `shape` and
    row-major when unsaid. One in the scratchpad is dense, a row's padding part of it, and starts at its storage's first
    element; what its padding holds is unsaid, so a kernel reads it under a mask, and may leave anything there; the
    storage may end before the last row's padding, and no other argument overlaps it: each has a slot of
    its own, but for one that is the same tensor as an earlier argument, whose number is `same_as`. `readers` is how
    each kernel of the graph that reads the tensor walks it: {"loops": [[size, elements a step]], "reduced": the same of
    those it folds}, and "lanes" where one takes the tensor's dimension of that step over the lanes whatever the graph
    has. `assigned` says that `sizes` are in the order of the layout the graph's assignment gave the tensor, minor
    dimensions last (scratchpad_layout)."""
    name: str
    role: str
    dtype: str
    shape: tuple
    memory: str = DRAM
    sizes: tuple = None
    strides: tuple = None
    readers: tuple = ()
    assigned: bool = False
    same_as: int = None

    def __post_init__(self):
        if self.memory not in (DRAM, SCRATCHPAD):
            raise ValueError(f"Arg.memory is {DRAM!r} or {SCRATCHPAD!r}, not {self.memory!r}: {self.name}")
        self.sizes = tuple(self.shape if self.sizes is None else self.sizes)
        self.strides = row_major_strides(self.sizes) if self.strides is None else tuple(self.strides)
        if len(self.sizes) != len(self.strides):
            raise ValueError(f"Arg.sizes and Arg.strides differ in length, {self.sizes} and {self.strides}: {self.name}")
        if self.memory == SCRATCHPAD:
            if not 0 <= math.prod(self.sizes) - self.numel < max(self.layout(1).columns, 1):
                raise ValueError(f"a scratchpad argument of sizes {self.sizes} in a storage of {self.numel}: {self.name}")

    @property
    def numel(self):
        return math.prod(self.shape)

    @property
    def nbytes(self):
        return self.numel * ITEMSIZE[self.dtype]

    def layout(self, lanes):
        """The ScratchpadLayout of the tensor over `lanes` lanes."""
        return scratchpad_layout(self.sizes, self.strides, lanes, self.assigned)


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

    def __post_init__(self):
        if not self.parallel_axes:
            self.parallel_axes = ("x", "y", "z")[:max(1, len(self.grid))]
        bad = [a for a in self.parallel_axes if a not in ("x", "y", "z")]
        if bad or len(set(self.parallel_axes)) != len(self.parallel_axes):
            raise ValueError(
                f"KernelSpec.parallel_axes is a set of distinct 'x'/'y'/'z', "
                f"outermost first; got {self.parallel_axes!r}")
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


JSON_FIELDS = ("name", "signature", "args", "grid", "grid_rule", "parallel_axes", "extra")
"""What a JSON spec carries: what the pipeline reads of a kernel that the Triton IR does not hold --
the signature's names and types, the grid, the rule, and each tensor's ARG_FIELDS. No kernel, reference or inputs:
a JSON spec is compiled, not checked."""

ARG_FIELDS = ("name", "role", "dtype", "shape", "memory", "sizes", "strides", "readers", "assigned", "same_as")
"""What a JSON spec states of each tensor, Arg's fields; those from `memory` on may be left out."""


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
    unknown = sorted({k for a in wanted for k in a} - set(ARG_FIELDS))
    if unknown:
        raise ValueError(f"a JSON spec's tensor holds {', '.join(ARG_FIELDS)}, not {', '.join(unknown)}")
    args = [Arg(a.get("name") or n, a["role"], a.get("dtype") or d, tuple(a["shape"]), a.get("memory") or DRAM,
                a.get("sizes"), a.get("strides"), tuple(a.get("readers", ())), a.get("assigned", False),
                a.get("same_as"))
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
