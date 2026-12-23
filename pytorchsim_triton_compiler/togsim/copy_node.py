"""A kernel object's copy node: a TOG of one work-item whose one load moves a kernel argument whole into one
buffer, launched before the kernel whose TOG reads that argument held, the kernel's ELF .spad holding it.
Built through the same skeleton -> EmitC -> C++ path as the kernel's TOG."""
import os

from ..driver import machine

DIR = "copy_node_{arg}"


def spad_bytes_per_lane(nbytes, lanes):
    """What a copy node's dispatch states: the `nbytes` it moves spread over the `lanes`, rounded up."""
    return -(-nbytes // lanes)


KINDS = ("copy_node", "copy")


def emit(workdir, arg, element_type, numel, nbytes, kind="copy_node"):
    """Write copy_node_<arg>/tog.cpp and tog.so in `workdir`; return its kernel_object.COPY_NODES entry.
    `element_type` is an MLIR type or a spec dtype name.
    `kind` "copy_node" is a kernel launch of its own, whose work-item waits for its load; "copy" is the TOG of an
    asynchronous copy (a stream's COPY_START): its load only, which the stream's COPY_DONE waits for."""
    if kind not in KINDS:
        raise ValueError(f"copy kind {kind!r} is none of {KINDS}")
    from ..contract import kernel_object
    from . import lower_to_emitc as l2e
    from .build_tog import ir
    spad = spad_bytes_per_lane(nbytes, machine.subtarget().vector_lanes)
    d = DIR.format(arg=arg)
    os.makedirs(os.path.join(workdir, d), exist_ok=True)
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    with ctx, ir.Location.unknown():
        module = skeleton(arg, element_type, numel, wait=kind == "copy_node")
        cpp = l2e.emitc_to_cpp(l2e.lower_to_emitc(module, spad))
    cpp_path = os.path.join(workdir, d, "tog.cpp")
    with open(cpp_path, "w") as fh:
        fh.write(cpp)
    l2e.compile_so(cpp_path, os.path.join(workdir, d, "tog.so"))
    return {"arg": arg, "bytes": nbytes, kernel_object.SPAD: spad, "tog_so": os.path.join(d, "tog.so")}


def skeleton(arg, element_type, numel, wait=True):
    """The skeleton+API module of the copy node: one load of `numel` elements of `arg`, signaling semaphore 0, and
    (`wait`) the wait on it."""
    from mlir.dialects import arith, func
    from . import togsim_ops as ts
    from ._mlir_util import i32, i64_array, str_attr
    from .build_tog import ir
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
        fn = func.FuncOp("kernel", ir.FunctionType.get([], []))
        block = fn.add_entry_block()
    with ir.InsertionPoint(block):
        idx = ir.IndexType.get()
        zero = arith.ConstantOp(idx, ir.IntegerAttr.get(idx, 0)).result
        ir.Operation.create(ts.DMA, results=[], operands=[zero, zero], attributes={
            ts.ATTR_DIR: i32(ts.DIR_LOAD), ts.ATTR_DIMS: i64_array([numel]), ts.ATTR_STRIDES: i64_array([1]),
            ts.ATTR_ELEM: str_attr(_elem(element_type)), ts.ATTR_IS_ASYNC: ir.BoolAttr.get(True),
            ts.ATTR_ARG_ID: i32(arg), ts.ATTR_INDIRECT: i32(0), "base": str_attr(f"arg{arg}")})
        if wait:
            ir.Operation.create(ts.MEMORY_BAR, results=[], operands=[zero])
        func.ReturnOp([])
    return module


SPEC_ELEM = {"float64": "f64", "float32": "f32", "float16": "f16", "bfloat16": "bf16", "int64": "i64",
             "int32": "i32", "int16": "i16", "int8": "i8", "uint64": "i64", "uint32": "i32", "uint16": "i16",
             "uint8": "i8", "bool": "i8", "float8_e4m3fn": "i8", "float8_e5m2": "i8"}


def _elem(ty):
    """The togsim.hpp element type of `ty`, a spec dtype name or an MLIR element type by its type class; an
    8-bit float's is i8, its bytes: togsim.hpp has no 8-bit float, and a transfer is timed by its bytes."""
    from .build_tog import ir
    if isinstance(ty, str):
        if ty not in SPEC_ELEM:
            raise RuntimeError(f"a copy node of {ty} elements moves no type a TOG can state")
        return SPEC_ELEM[ty]
    for cls, name in ((ir.BF16Type, "bf16"), (ir.F16Type, "f16"), (ir.F32Type, "f32"), (ir.F64Type, "f64"),
                      (ir.Float8E4M3FNType, "i8"), (ir.Float8E5M2Type, "i8")):
        if ty.typeid == cls.static_typeid:
            return name
    if ty.typeid == ir.IntegerType.static_typeid and ir.IntegerType(ty).width in (8, 16, 32, 64):
        return f"i{ir.IntegerType(ty).width}"
    raise RuntimeError(f"a copy node of {ty} elements moves no type a TOG can state")
