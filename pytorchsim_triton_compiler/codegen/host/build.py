"""The executable a host run starts: LLVM IR to an object for the machine it is built on, the C driver beside it,
the link, and the kernel object's manifest naming it."""
import os
import subprocess

from ... import toolchain
from ...contract import host_cpu, kernel_object
from ...driver import machine
from ...driver.stage import run_tool
from .. import c_driver
from ..c_driver import RUNTIME_SOURCE, runtime_flags
from . import wrapper

BF16_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bf16.ll")


def _isa():
    """llc's -mattr and the C compiler's flags for this machine; refused for a host that has not the features."""
    t = host_cpu.target()
    return t["llc"], t["cc"]


def _host_triple():
    """The triple llc builds for by default: the machine's own."""
    out = subprocess.run([toolchain.LLC, "--version"], capture_output=True, text=True).stdout
    return next(l.split(":", 1)[1].strip() for l in out.splitlines() if l.strip().startswith("Default target"))


def _spad_bytes(lowered):
    """The bytes per lane of the scratchpad the lowered module holds."""
    from ...passes.utils.ir_utils import module_facts
    from ...targets.host.spad_to_host_memory import SPAD_BYTES
    return int(module_facts(lowered)[0][SPAD_BYTES])


def build(ctx, lowered):
    """`lowered` (the LLVM dialect) as codegen/<kernel>.exe and kernel.json; the executable's path."""
    os.makedirs(ctx.path("codegen"), exist_ok=True)
    ll, opt_ll = ctx.path("codegen/kernel.ll"), ctx.path("codegen/kernel.opt.ll")
    obj, bf16_obj = ctx.path("codegen/kernel.o"), ctx.path("codegen/bf16.o")
    wrap_c = ctx.path("codegen/wrapper.c")
    out = ctx.path(f"codegen/{ctx.spec.name}.exe")
    triple = _host_triple()
    mattr, cc = _isa()
    run_tool(ctx, "codegen", [toolchain.MLIR_TRANSLATE, "-mlir-to-llvmir", lowered, "-o", ll])
    run_tool(ctx, "codegen", [toolchain.OPT, "-S", "-O3", f"-mtriple={triple}", f"-mattr={mattr}", ll, "-o", opt_ll])
    llc = [toolchain.LLC, f"-mtriple={triple}", f"-mattr={mattr}", "-fp-contract=off", "-relocation-model=pic",
           "-filetype=obj"]
    run_tool(ctx, "codegen", [*llc, "-O3", opt_ll, "-o", obj])
    run_tool(ctx, "codegen", [*llc, "-O2", BF16_SOURCE, "-o", bf16_obj])
    table = c_driver.runtime_attribute_table(lowered)
    with open(wrap_c, "w") as f:
        f.write(wrapper.generate(ctx.spec, table))
    runtime = [*runtime_flags(), RUNTIME_SOURCE] if table else []
    run_tool(ctx, "codegen", [toolchain.HOST_CC, "-O2", *cc, "-ffp-contract=off", wrap_c, wrapper.PLACEMENT_SOURCE, *wrapper.placement_flags(), *runtime, obj, bf16_obj,
                           "-o", out, "-lm"])
    manifest = kernel_object.write(
        ctx.workdir, ctx.spec, machine.subtarget(), kernel_addr=[0, 0], scratchpad_bytes_per_lane=_spad_bytes(lowered),
        runtime_attributes=table, grid_bound=ctx.grid_bound,
        artifacts={"host_binary": os.path.relpath(out, ctx.workdir), "llvm_ir": os.path.relpath(ll, ctx.workdir),
                   "wrapper_c": os.path.relpath(wrap_c, ctx.workdir)})
    kernel_object.set_host_cpu(ctx.workdir, host_cpu.built_for())
    ctx.log(f"[codegen] host binary: {out}; kernel object: {manifest}")
    return out
