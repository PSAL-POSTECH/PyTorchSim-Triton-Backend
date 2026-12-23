"""Stage `binary` -- the C driver the kernel ELF runs as: a static riscv64 Linux program (musl).
argv: the tensors' .raw paths, the record file's path (if any), the scalars (all or none), then an optional
[lo, hi) slice of the flattened grid."""
import os

from ..contract import placement as placements
from ..contract.kernel_object import (
    CYCLE_CALL_GLOBAL, CYCLE_CALLS, FROM_ZERO_ALIGNMENT, PROGRAM_KEY_SHIFT, RUNTIME_ATTRIBUTE_PROGRAM_ID,
    ITEMSIZE, RESIDENT_ADDRS_FILE, RUNTIME_ATTRIBUTE_TABLE_HASH, RUNTIME_ATTRIBUTE_WRITE, TENSOR_ADDRS_FILE,
    TOGSIM_VERSION_NUMBER, TRAILING_GRID_PARAMS, parameters, resident_entries, resident_regions, runtime_scalars)
from ..contract.gem5_samples import EDGE_TILE, SAMPLE_CLOSE, SAMPLE_OPEN
from ..contract.kernel_spec import is_read, is_written
from ..passes.conversion.pytorchsim_to_llvm import (
    KERNEL_SECTION, RESIDENT_AT_SYMBOL, SPAD_POISON_BYTES_SYMBOL, SPAD_POISON_WORD_SYMBOL)

C_TYPE = {
    "float64": "double",
    "float32": "float",
    "float16": "_Float16", "bfloat16": "_Float16",
    "float8_e5m2": "uint8_t", "float8_e4m3fn": "uint8_t",
    "int64": "int64_t",
    "int32": "int32_t",
    "int16": "int16_t",
    "int8": "int8_t",
    "uint64": "uint64_t",
    "uint32": "uint32_t",
    "uint16": "uint16_t",
    "uint8": "uint8_t",
    "bool": "int8_t",
}


_FLOAT_CTYPES = ("float", "double", "_Float16")


def _decl_args(spec):
    scalars = runtime_scalars(spec)
    parts = ["int64_t, void*" if kind == "tensor" else scalars[k][1] for kind, k in parameters(spec)]
    parts += ["int32_t"] * len(TRAILING_GRID_PARAMS)
    return ", ".join(parts)


def _call_args(spec):
    scalars = runtime_scalars(spec)
    parts = [f"1, &d_{spec.args[k].name}" if kind == "tensor" else f"s_{scalars[k][0]}"
             for kind, k in parameters(spec)]
    said = {"gridX": "gx", "gridY": "gy", "gridZ": "gz",
            "pidX": "pid_x", "pidY": "pid_y", "pidZ": "pid_z"}
    parts += [said[p] for p in TRAILING_GRID_PARAMS]
    return ", ".join(parts)


def _name_program(subtarget):
    """The dma_index_key that names this program to the model, spelled by the subtarget's target; nothing
    reads it since the model's index dumps are gone."""
    from ..targets import target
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


def _program_key():
    return " | ".join(f"(uint64_t)pid_{a} << {s}" for a, s in PROGRAM_KEY_SHIFT.items())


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


def _placement_decl(spec):
    return ["void pytorchsim_place_tensors(int n, const char *const *names, const uint64_t *nbytes,",
            "                              const unsigned char *is_read, char *const *paths, void **at);",
            "static const char *const pytorchsim_names[] = {"
            + ", ".join(f'"{a.name}"' for a in spec.args) + "};",
            "static const uint64_t pytorchsim_nbytes[] = {"
            + ", ".join(f"{a.nbytes}ULL" for a in spec.args) + "};",
            "static const unsigned char pytorchsim_is_read[] = {"
            + ", ".join("1" if is_read(a) else "0" for a in spec.args) + "};"]


RESIDENT_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resident_placement.c")
"""The C a kernel's residents are filled and gathered by, linked with the wrapper when it copies any."""


def resident_flags(subtarget):
    """What RESIDENT_SOURCE and the wrapper beside it are compiled with: `subtarget`'s banks and the file's name."""
    return [f"-I{os.path.dirname(RESIDENT_SOURCE)}", f"-DPYTORCHSIM_SPAD_BASE=0x{subtarget.spad_vaddr:x}ULL",
            f"-DPYTORCHSIM_SPAD_LANE_BYTES={subtarget.spad_size}ULL", f"-DPYTORCHSIM_LANES={subtarget.vector_lanes}",
            f'-DPYTORCHSIM_RESIDENT_FILE="{RESIDENT_ADDRS_FILE}"']


def _resident_lines(spec, subtarget, single_program):
    """(declarations, what main() runs before its grid, what after) for the residents `spec` copies; none of each
    when it copies none. The timed binary maps them packed down from the bank's top, wherever a launch puts them."""
    regions = resident_regions(resident_entries(spec, subtarget))
    if not regions:
        return [], [], []
    n, decl, rows = len(regions), ['#include "resident_placement.h"'], []
    for r in regions:
        a, at = spec.args[r["arg"]], RESIDENT_AT_SYMBOL.format(arg=r["arg"])
        pad = [1] * (8 - len(r["placement"]))
        decl.append(f"uint64_t {at};   /* where {a.name}'s resident starts in lane 0's bank */")
        rows.append(f'    {{"{a.name}", &{at}, (char *)c_{a.name}, {a.nbytes}ULL, {r["bytes_per_lane"]}ULL, '
                    f"{ITEMSIZE[a.dtype]}, {int(r['read'])}, {int(r['written'])}, "
                    f"{int(r['written'] and not r['read'] and is_read(a))}, {len(r['placement'])}, "
                    f"{{{', '.join(str(e) for e in [e for e, _ in r['placement']] + pad)}}}, "
                    f"{{{', '.join(str(s) for s in [s for _, s in r['placement']] + pad)}}}, \"\"}},")
    table = ["", f"  pytorchsim_resident residents[{n}] = {{", *rows, "  };"]
    if single_program:
        packed = placements.pack({r["arg"]: r["bytes_per_lane"] for r in regions}, subtarget.spad_size)
        offsets = ", ".join(f"{packed[r['arg']]}ULL" for r in regions)
        return decl, [*table, f"  static const uint64_t resident_offsets[] = {{{offsets}}};",
                      f"  pytorchsim_map_residents({n}, residents, resident_offsets);"], []
    return decl, [*table, f"  pytorchsim_read_residents({n}, residents);",
                  f"  pytorchsim_fill_residents({n}, residents);"], [f"  pytorchsim_gather_residents({n}, residents);"]


def _noalias_check(spec):
    """The launch's check of KernelSpec.noalias: an argument declared apart whose bytes meet another argument's
    (as placed: the placement file's addresses, or back to back) is refused, exit 3, before the kernel runs -- the
    compiler ordered its accesses on the promise. In the values binary only (Spike, the run whose results are
    checked): the cycle binary is timed by gem5, and a line more in its wrapper moves its code. No lines for a
    kernel that declares none."""
    out = []
    for i in spec.noalias:
        if not spec.args[i].nbytes:
            continue
        for j, b in enumerate(spec.args):
            if j == i or not b.nbytes or (j in spec.noalias and j < i):
                continue
            msg = f"torchsim wrapper: {spec.args[i].name} is declared noalias and meets {b.name}\\n"
            out.append(f"  if ((char *)at[{i}] < (char *)at[{j}] + {b.nbytes}ULL && "
                       f"(char *)at[{j}] < (char *)at[{i}] + {spec.args[i].nbytes}ULL) "
                       f"{{ write(2, \"{msg}\", {len(msg) - 1}); exit(3); }}")
    return out


RUNTIME_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime_attribute.c")
"""The C runtime a kernel's records are written by, linked with the wrapper when it records any."""


def runtime_flags():
    """What RUNTIME_SOURCE is compiled with: the version its record file's header states."""
    return [f"-DPYTORCHSIM_RUNTIME_ATTRIBUTE_VERSION={TOGSIM_VERSION_NUMBER}u"]


def _record_decl(table):
    return [f"const uint64_t {RUNTIME_ATTRIBUTE_TABLE_HASH} = 0x{table['table_hash']:x}ULL;",
            "void pytorchsim_runtime_attribute_open(const char *path);",
            "extern uint64_t pytorchsim_runtime_attribute_key;",
            f"void {RUNTIME_ATTRIBUTE_WRITE}(uint32_t id, const void *data, uint64_t nbytes);",
            "void pytorchsim_runtime_attribute_close(void);"]


def generate(spec, subtarget, single_program=False, poisoned=False, runtime_attributes=None):
    """The C source for the driver QEMU runs: `poisoned` (convert-pytorchsim-to-llvm.poisoned) refills every
    lane's slots before each program; `runtime_attributes` (the attribute table) opens the record file whose
    path follows the tensors', marks each program in it and closes it at the end."""
    resident_decl, fill_residents, gather_residents = _resident_lines(spec, subtarget, single_program)
    lines = [
        "/* generated by pytorchsim_triton_compiler/codegen/wrapper.py -- do not edit.",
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
        f"void {spec.name}({_decl_args(spec)});",
        "",
        "/* GNU ld defines these two only for an object that names them: the kernel's code, which the device reads",
        "   from the ELF's symbol table as the PC range of lane mode. */",
        f"extern char __start_{KERNEL_SECTION}[], __stop_{KERNEL_SECTION}[];",
        f"char *const pytorchsim_compute_kernel_range[2] __attribute__((used)) = "
        f"{{ __start_{KERNEL_SECTION}, __stop_{KERNEL_SECTION} }};",
        *(_poison_decl(subtarget) if poisoned else []),
        *([f"int64_t {CYCLE_CALL_GLOBAL};   /* the call each start marker hands gem5 */"]
          if single_program else []),
        *(_record_decl(runtime_attributes) if runtime_attributes else []),
        *(_placement_decl(spec) if spec.args else []),
        *resident_decl,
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
        if not single_program:   # the values binary (Spike); the cycle binary gem5 times is left as it was
            lines += _noalias_check(spec)
    for i, a in enumerate(spec.args):
        c = C_TYPE[a.dtype]
        lines.append(f"  {c}* c_{a.name} = ({c}*)at[{i}];")

    lines.append("")
    for a in spec.args:
        lines.append(f"  pytorchsim_memref_1d d_{a.name} = "
                     f"{{ c_{a.name}, c_{a.name}, 0, {a.numel}, 1 }};")

    lines += fill_residents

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
            parse = (f"strtod(argv[{i}], 0)" if ctype in _FLOAT_CTYPES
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
        "  for (int64_t f = lo; f < hi; ++f) {",
        "    int32_t pid_x = (int32_t)(f % gx);",
        "    int32_t pid_y = (int32_t)((f / gx) % gy);",
        "    int32_t pid_z = (int32_t)(f / ((int64_t)gx * gy));",
        *([] if single_program else [_name_program(subtarget)]),
        *(["    poison_spad();"] if poisoned else []),
        *([f"    pytorchsim_runtime_attribute_key = {_program_key()};",
           f"    {RUNTIME_ATTRIBUTE_WRITE}(0x{RUNTIME_ATTRIBUTE_PROGRAM_ID:x}u, 0, 0);"] if records else []),
        *([f"    for ({CYCLE_CALL_GLOBAL} = 0; {CYCLE_CALL_GLOBAL} < {CYCLE_CALLS}; "
            f"++{CYCLE_CALL_GLOBAL}) {{",
           f"      __asm__ volatile(\"li a0, {EDGE_TILE}\\n\\tmv a1, %0\\n\\t{SAMPLE_OPEN}\\n\\t{SAMPLE_CLOSE}\" "
           f":: \"r\"({CYCLE_CALL_GLOBAL}) : \"a0\", \"a1\", \"memory\");"] if single_program else []),
        f"    {spec.name}({_call_args(spec)});",
        *(["    }"] if single_program else []),
        "  }",
        "",
    ]
    if records:
        lines.append("  pytorchsim_runtime_attribute_close();")

    lines += gather_residents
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
