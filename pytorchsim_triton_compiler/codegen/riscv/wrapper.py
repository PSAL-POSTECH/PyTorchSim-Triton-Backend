"""Stage `binary` -- the C driver the kernel ELF runs as (a static riscv64 Linux program, musl): the shared driver
(codegen/wrapper.py) with this codegen's placement of the tensors in the DRAM QEMU maps, the program marker the model reads, the scratchpad
poison and the cycle binary's repeated call."""
import os

from ...contract.kernel_object import (
    CYCLE_CALL_GLOBAL, FROM_ZERO_ALIGNMENT, TENSOR_ADDRS_FILE)
from .. import wrapper as shared
from ..wrapper import (  # noqa: F401
    C_TYPE, RUNTIME_SOURCE, _program_key, find_override, runtime_flags)
from .pytorchsim_to_llvm import KERNEL_SECTION, SPAD_POISON_BYTES_SYMBOL, SPAD_POISON_WORD_SYMBOL


def _name_program(subtarget):
    """The dma_index_key that names this program to the model, spelled by the subtarget's target; nothing
    reads it since the model's index dumps are gone."""
    from ...targets import target
    dma = target(subtarget)
    key = _program_key()
    return (f'    __asm__ volatile("{dma.insn(dma.INDEX_KEY, "%0", "x0")}" '
            f': : "r"({key}) : "memory");')


def _poison_decl(subtarget):
    """poison_spad(): every lane's bank, as far as the slots reach, refilled with the lowered module's
    poison word -- .spad's own image reaches lane 0 alone. Strong externs: a module lowered without
    poison does not link with it."""
    return [
        f"extern const int64_t {SPAD_POISON_BYTES_SYMBOL};",
        f"extern const uint64_t {SPAD_POISON_WORD_SYMBOL};",
        "static void poison_spad(void) {",
        f"  for (int64_t lane = 0; lane < {subtarget.vector_lanes}; ++lane) {{",
        f"    volatile uint64_t *p = (volatile uint64_t *)(0x{subtarget.spad_vaddr:x}ULL + "
        f"(uint64_t)lane * {subtarget.spad_size}ULL);",
        f"    for (int64_t i = 0; i < {SPAD_POISON_BYTES_SYMBOL} / 8; ++i) "
        f"p[i] = {SPAD_POISON_WORD_SYMBOL};",
        "  }",
        "}",
    ]


def libc_flags(musl_specs):
    """What the link takes for the driver's libc: musl through its gcc specs at `musl_specs`, static and not
    position-independent, so the program's segments sit at the linker's fixed text base, below the scratchpad
    window and the DRAM the driver maps."""
    return ["-specs", musl_specs, "-static", "-no-pie"]


def _kernel_range():
    return [
        "",
        "/* GNU ld defines these two only for an object that names them: the kernel's code, which the device reads",
        "   from the ELF's symbol table as the PC range of lane mode. */",
        f"extern char __start_{KERNEL_SECTION}[], __stop_{KERNEL_SECTION}[];",
        f"char *const pytorchsim_compute_kernel_range[2] __attribute__((used)) = "
        f"{{ __start_{KERNEL_SECTION}, __stop_{KERNEL_SECTION} }};"]


PLACEMENT_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tensor_placement.c")
"""The C every generated wrapper places its tensor buffers with, pytorchsim_place_tensors."""


def placement_flags(subtarget):
    """What PLACEMENT_SOURCE is compiled with: `subtarget`'s DRAM base, the placement file's name and the
    from-0 alignment."""
    return [f"-DPYTORCHSIM_DRAM_BASE=0x{subtarget.dram_base:x}ULL",
            f'-DPYTORCHSIM_PLACEMENT_FILE="{TENSOR_ADDRS_FILE}"',
            f"-DPYTORCHSIM_FROM_ZERO_ALIGNMENT={FROM_ZERO_ALIGNMENT}ULL"]


def generate(spec, subtarget, single_program=False, poisoned=False, runtime_attributes=None):
    """The C source for the driver QEMU runs: `poisoned` (convert-pytorchsim-to-llvm.poisoned) refills every
    lane's slots before each program; `runtime_attributes` (the attribute table) opens the record file."""
    flavor = shared.Flavor(
        "pytorchsim_triton_compiler/codegen/riscv/wrapper.py",
        lambda single, poison: [
            *_kernel_range(),
            *(_poison_decl(subtarget) if poison else []),
            *([f"int64_t {CYCLE_CALL_GLOBAL};   /* the call each start marker hands gem5 */"] if single else [])],
        lambda single, poison: [
            *([] if single else [_name_program(subtarget)]),
            *(["    poison_spad();"] if poison else [])])
    return shared.generate(spec, flavor, single_program, poisoned, runtime_attributes)
