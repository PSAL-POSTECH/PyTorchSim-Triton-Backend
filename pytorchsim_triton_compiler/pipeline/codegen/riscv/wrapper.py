"""Step codegen, riscv -- the C driver the kernel ELF runs as: a static riscv64 Linux program (musl).
argv: the tensors' .raw paths, the record file's path (if any), the scalars (all or none), then an optional
[lo, hi) slice of the flattened grid."""
import os

from ....contract.kernel_object import (
    CYCLE_CALL_GLOBAL, CYCLE_CALLS, FROM_ZERO_ALIGNMENT, PROGRAM_KEY_SHIFT, RUNTIME_ATTRIBUTE_PROGRAM_ID,
    RUNTIME_ATTRIBUTE_WRITE, TENSOR_ADDRS_FILE, runtime_scalars)
from ....contract.kernel_spec import OUT, SCRATCHPAD, is_written
from ....contract.scratchpad import PROLOGUE, argument_symbol
from ..c_driver import (  # noqa: F401
    C_TYPE, FLOAT_CTYPES, RUNTIME_SOURCE, call_args, decl_args, placement_decl, program_key, record_decl, runtime_flags)
from .reserve_scratchpad import KERNEL_SECTION, SCRATCHPAD_POISON_BYTES_SYMBOL, SCRATCHPAD_POISON_WORD_SYMBOL


def _poison_decl(subtarget):
    """poison_spad(): every lane's bank, as far as the slots reach, refilled with the lowered module's
    poison word -- .spad's own image reaches lane 0 alone. Strong externs: a module lowered without
    poison does not link with it."""
    return [
        f"extern const int64_t {SCRATCHPAD_POISON_BYTES_SYMBOL};",
        f"extern const uint64_t {SCRATCHPAD_POISON_WORD_SYMBOL};",
        "static void poison_spad(void) {",
        f"  for (int64_t lane = 0; lane < {subtarget.vector_lanes}; ++lane) {{",
        f"    volatile uint64_t *p = (volatile uint64_t *)(0x{subtarget.spad_vaddr:x}ULL + "
        f"(uint64_t)lane * {subtarget.spad_size}ULL);",
        f"    for (int64_t i = 0; i < {SCRATCHPAD_POISON_BYTES_SYMBOL} / 8; ++i) "
        f"p[i] = {SCRATCHPAD_POISON_WORD_SYMBOL};",
        "  }",
        "}",
    ]


def _slot_decl(spec, subtarget, prologue):
    """copy_slot(): a scratchpad argument's tensor from its DRAM image into its slot, or back, element by element where
    its ScratchpadLayout puts each, none past the image's `stored`, a tensor of one element into every lane; lane 0's
    part of the slot is the symbol, each lane's a bank further."""
    held = [k for k, a in enumerate(spec.args) if a.memory == SCRATCHPAD and a.same_as is None]
    return [] if not held else [
        *(f"extern char {argument_symbol(k)}[];" for k in held),
        *([f"void {PROLOGUE}(void);"] if prologue else []),
        "static void copy_slot(char *slot, char *image, int64_t rows, int64_t columns, int64_t step, int64_t run,",
        "                      int64_t inner, int64_t pitch, int64_t stored, size_t width, int into) {",
        "  for (int64_t r = 0; r < rows; ++r)",
        "    for (int64_t c = 0; c < columns; ++c) {",
        f"      char *s = slot + c % {subtarget.vector_lanes} * {subtarget.spad_size}LL",
        f"                     + (c / {subtarget.vector_lanes} * pitch + r) * (int64_t)width;",
        "      int64_t m = (r / run / inner * run + r % run) * inner + r / run % inner;",
        "      int64_t e = (m / step * columns + c) * step + m % step;",
        "      if (e >= stored) continue;",
        "      char *d = image + e * (int64_t)width;",
        f"      for (int lane = 0; lane < (into && rows * columns == 1 ? {subtarget.vector_lanes} : 1); ++lane)",
        f"        memcpy(into ? s + lane * {subtarget.spad_size}LL : d, into ? d : s, width);",
        "    }",
        "}",
    ]


def _copy_slots(spec, subtarget, into, prologue=False):
    """The calls of copy_slot() that fill every scratchpad argument's slot, once each and from an argument that is read
    where one of it is, then the call of a kernel's `prologue`, or copy back each one written."""
    symbol = lambda k, a: argument_symbol(k if a.same_as is None else a.same_as)
    copied = [(k, a) for k, a in enumerate(spec.args) if a.memory == SCRATCHPAD and (into or is_written(a))]
    if into:
        filled = {}
        for k, a in sorted(copied, key=lambda at: at[1].role == OUT):
            filled.setdefault(symbol(k, a), (k, a))
        copied = sorted(filled.values())
    for k, a in copied:
        at = a.layout(subtarget.vector_lanes)
        yield (f"  copy_slot({symbol(k, a)}, (char *)c_{a.name}, {at.rows}, {at.columns}, {at.step}, "
               f"{at.run_rows}, {at.inner_step}, {at.padded_rows}, {a.numel}, sizeof *c_{a.name}, {int(into)});")
    if prologue:
        yield f"  {PROLOGUE}();"


def libc_flags(musl_specs):
    """What the link takes for the driver's libc: musl through its gcc specs at `musl_specs`, static and not
    position-independent, so the program's segments sit at the linker's fixed text base, below the scratchpad
    window and the DRAM the driver maps."""
    return ["-specs", musl_specs, "-static", "-no-pie"]


PLACEMENT_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tensor_placement.c")
"""The C every generated wrapper places its tensor buffers with, pytorchsim_place_tensors."""


def placement_flags(subtarget):
    """What PLACEMENT_SOURCE is compiled with: `subtarget`'s DRAM base, the placement file's name and the
    from-0 alignment."""
    return [f"-DPYTORCHSIM_DRAM_BASE=0x{subtarget.dram_base:x}ULL",
            f'-DPYTORCHSIM_PLACEMENT_FILE="{TENSOR_ADDRS_FILE}"',
            f"-DPYTORCHSIM_FROM_ZERO_ALIGNMENT={FROM_ZERO_ALIGNMENT}ULL"]


def generate(spec, subtarget, single_program=False, poisoned=False, runtime_attributes=None, prologue=False):
    """The C source for the driver QEMU runs: `poisoned` (reserve_scratchpad.poisoned) refills every lane's slots before
    each program, a scratchpad argument's is filled before the first and copied back after the last; `runtime_attributes`
    (the attribute table) opens the record file whose path follows the tensors', marks each program in it and closes it;
    `prologue`: the kernel has a PROLOGUE, run once before the first program, but not with `single_program`."""
    lines = [
        "/* generated by pytorchsim_triton_compiler/codegen/riscv/wrapper.py -- do not edit.",
        "   See the module docstring for the two ABI facts this encodes. */",
        "#include <stdint.h>",
        "#include <stdlib.h>",
        "#include <unistd.h>",
        "#include <fcntl.h>",
        "#include <string.h>",
        "",
        "/* The ranked descriptor an unranked memref argument points at. */",
        "typedef struct {",
        "  void *allocated;",
        "  void *aligned;",
        "  int64_t offset;",
        "  int64_t size;",
        "  int64_t stride;",
        "} pytorchsim_memref_1d;",
    ]
    lines += [
        "",
        f"void {spec.name}({decl_args(spec)});",
        "",
        "/* GNU ld defines these two only for an object that names them: the kernel's code, which the device reads",
        "   from the ELF's symbol table as the PC range of lane mode. */",
        f"extern char __start_{KERNEL_SECTION}[], __stop_{KERNEL_SECTION}[];",
        f"char *const pytorchsim_compute_kernel_range[2] __attribute__((used)) = "
        f"{{ __start_{KERNEL_SECTION}, __stop_{KERNEL_SECTION} }};",
        *(_poison_decl(subtarget) if poisoned else []),
        *([] if single_program else _slot_decl(spec, subtarget, prologue)),
        *([f"int64_t {CYCLE_CALL_GLOBAL};   /* the call each start marker hands gem5 */"]
          if single_program else []),
        *(record_decl(runtime_attributes) if runtime_attributes else []),
        *(placement_decl(spec) if spec.args else []),
        "",
        *([
            "/* An inout argument's bytes live in a private mapping of this very file (pytorchsim_place_tensors), so the",
            "   file is cut to n after the write, never before it: truncating first drops the mapping's pages on Linux. */",
            "static int dump_arg(const void *p, size_t n, const char *path) {",
            "  int fd = open(path, O_WRONLY | O_CREAT, 0644);",
            "  if (fd == -1) return -1;",
            "  for (size_t done = 0; done < n;) {",
            "    ssize_t w = write(fd, (const char *)p + done, n - done);",
            "    if (w <= 0) { close(fd); return -1; }",
            "    done += (size_t)w;",
            "  }",
            "  if (ftruncate(fd, (off_t)n) != 0) { close(fd); return -1; }",
            "  return close(fd);",
            "}",
        ] if spec.args else []),
        "",
        "int main(int argc, char *argv[]) {",
    ]

    n = len(spec.args)
    if n:
        lines.append(f"  void *at[{n}];")
        lines.append(f"  pytorchsim_place_tensors({n}, pytorchsim_names, pytorchsim_nbytes, "
                     f"pytorchsim_is_read, argc > {n} ? argv + 1 : 0, at);")
    for i, a in enumerate(spec.args):
        c = C_TYPE[a.dtype]
        lines.append(f"  {c}* c_{a.name} = ({c}*)at[{i}];")

    lines.append("")
    for a in spec.args:
        lines.append(f"  pytorchsim_memref_1d d_{a.name} = "
                     f"{{ c_{a.name}, c_{a.name}, 0, {a.numel}, 1 }};")

    nargs = len(spec.args)
    records = bool(runtime_attributes)
    if records:
        nargs += 1
        lines.append(f"  pytorchsim_runtime_attribute_open(argc > {nargs} ? argv[{nargs}] : 0);")
    scalars = runtime_scalars(spec)
    ns = len(scalars)
    if scalars:
        lines.append("")
        lines.append(f"  /* The launch's scalar values follow the {nargs} tensor paths, "
                     f"all {ns} or none; none means the spec's defaults. */")
        for name, ctype, default in scalars:
            lines.append(f"  {ctype} s_{name} = ({ctype}){0 if default is None else default};")
        lines.append(f"  if (argc > {nargs + ns}) {{")
        for i, (name, ctype, _) in enumerate(scalars, start=nargs + 1):
            parse = (f"strtod(argv[{i}], 0)" if ctype in FLOAT_CTYPES
                     else f"strtoll(argv[{i}], 0, 10)")
            lines.append(f"    s_{name} = ({ctype}){parse};")
        lines.append("  }")
    nargs += ns
    limit = 1 << PROGRAM_KEY_SHIFT["y"]
    if single_program:
        grid_lines = [
            "",
            f"  /* ONE program called {CYCLE_CALLS} times: cycle sampling. */",
            "  int32_t gx = 1, gy = 1, gz = 1;",
            "  int64_t lo = 0, hi = 1;",
        ]
    else:
        grid_lines = [
            "",
            f"  /* The launch grid, flattened: argv[{nargs + 1}..{nargs + 3}] are its extents (a launch without",
            f"     them is refused), argv[{nargs + 4}]/argv[{nargs + 5}] slice it. */",
            f"  if (argc < {nargs + 4}) return 3;",
            f"  int32_t gx = atoi(argv[{nargs + 1}]), gy = atoi(argv[{nargs + 2}]), gz = atoi(argv[{nargs + 3}]);",
            f"  if (gx < 1 || gy < 1 || gz < 1 || gx > {limit} || gy > {limit} || gz > {limit}) return 4;",
            "  int64_t lo = 0, hi = (int64_t)gx * gy * gz;",
            f"  if (argc > {nargs + 5}) {{",
            f"    lo = atol(argv[{nargs + 4}]);",
            f"    int64_t cut = atol(argv[{nargs + 5}]);",
            "    if (cut < hi) hi = cut;",
            "  }",
        ]
    lines += [
        *grid_lines,
        *([] if single_program else _copy_slots(spec, subtarget, True, prologue)),
        "  for (int64_t f = lo; f < hi; ++f) {",
        "    int32_t pid_x = (int32_t)(f % gx);",
        "    int32_t pid_y = (int32_t)((f / gx) % gy);",
        "    int32_t pid_z = (int32_t)(f / ((int64_t)gx * gy));",
        *(["    poison_spad();"] if poisoned else []),
        *([f"    pytorchsim_runtime_attribute_key = {program_key()};",
           f"    {RUNTIME_ATTRIBUTE_WRITE}(0x{RUNTIME_ATTRIBUTE_PROGRAM_ID:x}u, 0, 0);"] if records else []),
        *([f"    for ({CYCLE_CALL_GLOBAL} = 0; {CYCLE_CALL_GLOBAL} < {CYCLE_CALLS}; "
            f"++{CYCLE_CALL_GLOBAL})"] if single_program else []),
        f"    {spec.name}({call_args(spec)});",
        "  }",
        *([] if single_program else _copy_slots(spec, subtarget, False)),
        "",
    ]
    if records:
        lines.append("  pytorchsim_runtime_attribute_close();")

    for i, a in enumerate(spec.args, start=1):
        if is_written(a):
            lines.append(
                f"  if (argc > {i} && dump_arg(c_{a.name}, {a.nbytes}ULL, argv[{i}])) return 5;")

    lines += ["  return 0;", "}", ""]
    return "\n".join(lines)


def find_override(kernel_path):
    """Hand-written wrapper next to the kernel file, if present."""
    cand = os.path.splitext(kernel_path)[0] + "_wrapper.c"
    return cand if os.path.exists(cand) else None
