"""What the C drivers of every codegen share: the C type of each dtype, the declarations and calls of a kernel's
arguments, the tensor placement and the runtime attribute records, and the table of those records a lowered module states."""
import os

from ..contract.kernel_object import (
    PROGRAM_KEY_SHIFT, RUNTIME_ATTRIBUTE_TABLE_HASH, RUNTIME_ATTRIBUTE_WRITE, TOGSIM_VERSION_NUMBER,
    TRAILING_GRID_PARAMS, parameters, runtime_scalars)
from ..contract.kernel_spec import is_read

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


FLOAT_CTYPES = ("float", "double", "_Float16")


def decl_args(spec):
    scalars = runtime_scalars(spec)
    parts = ["int64_t, void*" if kind == "tensor" else scalars[k][1] for kind, k in parameters(spec)]
    parts += ["int32_t"] * len(TRAILING_GRID_PARAMS)
    return ", ".join(parts)


def call_args(spec):
    scalars = runtime_scalars(spec)
    parts = [f"1, &d_{spec.args[k].name}" if kind == "tensor" else f"s_{scalars[k][0]}"
             for kind, k in parameters(spec)]
    said = {"gridX": "gx", "gridY": "gy", "gridZ": "gz",
            "pidX": "pid_x", "pidY": "pid_y", "pidZ": "pid_z"}
    parts += [said[p] for p in TRAILING_GRID_PARAMS]
    return ", ".join(parts)


def program_key():
    return " | ".join(f"(uint64_t)pid_{a} << {s}" for a, s in PROGRAM_KEY_SHIFT.items())


def placement_decl(spec):
    return ["void pytorchsim_place_tensors(int n, const char *const *names, const uint64_t *nbytes,",
            "                              const unsigned char *is_read, char *const *paths, void **at);",
            "static const char *const pytorchsim_names[] = {"
            + ", ".join(f'"{a.name}"' for a in spec.args) + "};",
            "static const uint64_t pytorchsim_nbytes[] = {"
            + ", ".join(f"{a.nbytes}ULL" for a in spec.args) + "};",
            "static const unsigned char pytorchsim_is_read[] = {"
            + ", ".join("1" if is_read(a) else "0" for a in spec.args) + "};"]


RUNTIME_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime_attribute.c")
"""The C runtime a kernel's records are written by, linked with the wrapper when it records any."""


def runtime_flags():
    """What RUNTIME_SOURCE is compiled with: the version its record file's header states."""
    return [f"-DPYTORCHSIM_RUNTIME_ATTRIBUTE_VERSION={TOGSIM_VERSION_NUMBER}u"]


def record_decl(table):
    return [f"const uint64_t {RUNTIME_ATTRIBUTE_TABLE_HASH} = 0x{table['table_hash']:x}ULL;",
            "void pytorchsim_runtime_attribute_open(const char *path);",
            "extern uint64_t pytorchsim_runtime_attribute_key;",
            f"void {RUNTIME_ATTRIBUTE_WRITE}(uint32_t id, const void *data, uint64_t nbytes);",
            "void pytorchsim_runtime_attribute_close(void);"]


def runtime_attribute_table(lowered):
    """The attribute table the lowered module at `lowered` states (pytorchsim-lower-runtime-attributes's
    TABLE), or None."""
    import json
    from ..passes.transforms.lower_runtime_attributes import TABLE
    from ..passes.utils.ir_utils import module_facts
    from .. import toolchain
    toolchain.ensure_bindings()
    attrs = module_facts(lowered)[0]
    return json.loads(attrs[TABLE]) if TABLE in attrs else None
