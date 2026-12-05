"""The executable a host run starts: LLVM IR to an object for the machine it is built on, the C driver beside it,
the link."""
import os

from ... import toolchain
from ...contract import host_cpu, kernel_object
from ...driver import machine, stats
from ...driver.stage import run_tool
from .. import wrapper as shared
from . import wrapper


BF16_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bf16.ll")


def _host_triple():
    """The triple llc builds for by default: the machine's own."""
    import subprocess
    out = subprocess.run([toolchain.LLC, "--version"], capture_output=True, text=True).stdout
    return next(l.split(":", 1)[1].strip() for l in out.splitlines() if l.strip().startswith("Default target"))


def _spad_bytes(lowered):
    """The bytes per lane of the scratchpad the lowered module holds (the manifest's SPAD, as the ELF's .spad is)."""
    from ...passes.utils.ir_utils import module_facts
    from .spad_to_host_memory import SPAD_BYTES
    return int(module_facts(lowered)[0][SPAD_BYTES])


def build_kernel_object(ctx):
    """10-lowered.mlir as `11-<kernel>.host`, and the manifest naming it."""
    from ...passes import widths
    lowered = ctx.path("10-lowered.mlir")
    ll, opt_ll = ctx.path("11-kernel.ll"), ctx.path("11-kernel.opt.ll")
    obj, wrap_c = ctx.path("11-kernel.o"), ctx.path("11-wrapper.c")
    out = ctx.path(f"11-{ctx.spec.name}.host")
    triple = _host_triple()
    run_tool(ctx, "binary", [toolchain.MLIR_TRANSLATE, "-mlir-to-llvmir", lowered, "-o", ll])
    run_tool(ctx, "binary", [toolchain.OPT, "-S", "-O3", f"-mtriple={triple}", "-mcpu=native", ll, "-o", opt_ll])
    run_tool(ctx, "binary", [toolchain.LLC, "-O3", f"-mtriple={triple}", "-mcpu=native", "-relocation-model=pic",
                             "-filetype=obj", opt_ll, "-o", obj])
    bf16_obj = ctx.path("11-bf16.o")
    run_tool(ctx, "binary", [toolchain.LLC, "-O2", f"-mtriple={triple}", "-mcpu=native", "-relocation-model=pic",
                             "-filetype=obj", BF16_SOURCE, "-o", bf16_obj])
    table = shared.runtime_attribute_table(lowered)
    with open(wrap_c, "w") as f:
        f.write(wrapper.generate(ctx.spec, table))
    ctx.log(f"[binary] generated wrapper {os.path.basename(wrap_c)}")
    runtime = [*shared.runtime_flags(), shared.RUNTIME_SOURCE] if table else []
    run_tool(ctx, "binary", [toolchain.HOST_CC, "-O2", wrap_c, wrapper.PLACEMENT_SOURCE, *runtime, obj, bf16_obj, "-o", out, "-lm"])
    ctx.loops_settled = True
    manifest = kernel_object.write(
        ctx.workdir, ctx.spec, machine.subtarget(), kernel_addr=[0, 0], spad_bytes_per_lane=_spad_bytes(lowered),
        runtime_attributes=table, widths=widths.read(ctx.path("09-custom.mlir")), grid_bound=ctx.grid_bound,
        artifacts={"host_binary": os.path.basename(out),
                   "post_vcix_ir": "09-custom.mlir" if os.path.exists(ctx.path("09-custom.mlir")) else None,
                   "llvm_ir": os.path.basename(ll), "wrapper_c": os.path.basename(wrap_c),
                   "quality": stats.FILENAME if os.path.exists(ctx.path(stats.FILENAME)) else None})
    kernel_object.set_host_cpu(ctx.workdir, host_cpu.read())
    ctx.log(f"[binary] host binary: {out}")
    ctx.log(f"[binary] kernel object: {manifest}")
    return out
