"""The `pytorchsim` dialect: the python extension it lives in (shared with dialect/togsim.py,
dialect/pytorchsim_extern.py and every target's dialect module), the op
classes ODS generates from the same .td, and what ODS cannot state -- which of a transfer's attributes
speak per axis, and the `dram_arg` values that name no argument. RECORD_TRANSFER and RECORD_WAIT name the togsim
records the target-specific step leaves for them, TRANSFER_OPS and WAIT_OPS both."""
import ctypes
import glob
import hashlib
import importlib.util
import os
import sys
from collections import namedtuple

BUILD = os.path.join(os.environ.get("PYTORCHSIM_PREFIX", "/opt/pytorchsim"), "pytorchsim-dialect-build")

_done = [False]
_ext = [None]


def _load_from_build(name, pattern, package=__package__):
    hits = sorted(glob.glob(os.path.join(BUILD, pattern)))
    if not hits:
        raise ImportError(
            f"{os.path.join(BUILD, pattern)} is missing: the dialect build at {BUILD} "
            f"did not produce it: `setup/toolchain.sh dialect`.")
    spec = importlib.util.spec_from_file_location(f"{package}.{name}", hits[0])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_generated(name):
    return _load_from_build(name, name + ".py")


_BUILT_FROM = ("dialect/src", "targets")
_BUILT_SUFFIXES = (".td", ".h", ".cpp", ".py", ".txt", ".cmake")


def _source_hashes(package):
    """{path under `package`: SHA-256} of every file the dialect build is made from (dialect/src/CMakeLists.txt,
    STAMPED: the same directories and suffixes)."""
    out = {}
    for top in _BUILT_FROM:
        for here, _, names in os.walk(os.path.join(package, top)):
            for name in names:
                if name.endswith(_BUILT_SUFFIXES):
                    path = os.path.join(here, name)
                    with open(path, "rb") as f:
                        out[os.path.relpath(path, package)] = hashlib.sha256(f.read()).hexdigest()
    return out


def _refuse_a_stale_build():
    """An ImportError when the build is of other sources than this checkout's: the .td its op classes come from,
    or the C++ that answers for an op (its effects, its verifier). A package without the sources is taken as built."""
    package = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(os.path.join(package, "dialect", "src", "CMakeLists.txt")):
        return
    want = _source_hashes(package)
    try:
        got = _load_generated("_pytorchsim_stamp").SOURCE_SHA256
    except (ImportError, AttributeError):
        raise ImportError(
            f"the dialect build at {BUILD} carries no stamp of its sources, so nothing says which "
            f"schema its op classes came from. Rebuild it -- `ninja -C {BUILD}`.") from None
    stale = sorted(n for n in set(want) | set(got) if want.get(n) != got.get(n))
    if stale:
        raise ImportError(
            f"the dialect build at {BUILD} was made from a different "
            f"{', '.join(stale)}: its op classes, operand table and what it states of an op are not "
            f"this checkout's, and an op built from them can be silently wrong. "
            f"Rebuild it -- `ninja -C {BUILD}`.")


_refuse_a_stale_build()
_load_generated("_pytorchsim_ops_gen")
from ._pytorchsim_ops_gen import *  # noqa: E402,F401,F403
from ._pytorchsim_ops_gen import BankViewOp, TransferOp, WaitOp  # noqa: E402,F401
RECORD_TRANSFER, RECORD_WAIT, RECORD_ACCESS = "togsim.transfer", "togsim.wait", "togsim.access"
"""What tpu-lower-transfer, tpu-lower-wait and the tpu strided passes leave of a transfer, a wait and a strided access: the
records the TOG reads."""
TRANSFER_OPS = (TransferOp.OPERATION_NAME, RECORD_TRANSFER)
WAIT_OPS = (WaitOp.OPERATION_NAME, RECORD_WAIT)
_TABLE = _load_generated("_pytorchsim_operands")
# The enum bindings import `..ir` as upstream's dialect modules do, so they load beside those.
Direction = _load_from_build("_pytorchsim_enum_gen", "_pytorchsim_enum_gen.py", "mlir.dialects").Direction


def register():
    """Put `pytorchsim`, `pytorchsim_extern`, `togsim` and every target's dialect in the
    bindings' GLOBAL registry, once, and let `.opview` find the
    classes above and the sibling modules'."""
    if _done[0]:
        return
    from mlir._mlir_libs import _mlir, get_dialect_registry
    ext = _load_from_build("_pytorchsim_ext", "_pytorchsim_ext*.so")
    ext.insert_into_registry(get_dialect_registry())
    _ext[0] = ext
    _mlir.globals.append_dialect_search_prefix(__package__)
    _mlir.ir._OperationBase.__hash__ = _address
    _done[0] = True


_pointer = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi))


def _address(op):
    """An op's hash, by what its == compares: the bindings' own is of what the op says, which the trips of an unrolled
    loop share, so that a dict of them is quadratic, and which changes with its operands, so that its key is lost."""
    return _pointer(op.operation._CAPIPtr, b"mlir.ir.Operation._CAPIPtr") >> 4


def native():
    """The compiled module: the dialects, and the inner loops of passes that are too slow in Python (OrderRun.h)."""
    register()
    return _ext[0]


def ops_named(op, *patterns):
    """Every Operation under `op`, not `op` itself, in pre-order, that one of `patterns` matches: an op name,
    `<dialect>.*` or `*`, each alone or followed by `[<attribute>]`, which the op must then have."""
    return native().ops_named(getattr(op, "operation", op), list(patterns))


def ops_that(op, kind):
    """Every Operation under `op`, not `op` itself, in pre-order, that is of `kind`, a name of the extension's OpKind."""
    ext = native()
    return ext.ops_that(getattr(op, "operation", op), getattr(ext.OpKind, kind))


EFFECTS = ("read", "write", "allocate", "free", "sync")
"""What effects_on and effects_of answer, in the bit order _pytorchsim_ext states them; "sync" is an effect on
the transfers in flight into or out of a buffer (pytorchsim::InFlight), not on its data."""
UNKNOWN = frozenset({"unknown"})


def effects_on(op, value):
    """Which of EFFECTS `op` states it has on `value`, off MemoryEffectOpInterface; UNKNOWN when
    `op` states no effects at all."""
    bits = _ext[0].effects_on(getattr(op, "operation", op), value)
    if bits < 0:
        return UNKNOWN
    return frozenset(name for k, name in enumerate(EFFECTS) if bits >> k & 1)


def effects_list(op):
    """Each effect `op` states itself as (mode, resource, value), or None when it states nothing: mode one of "read",
    "write", "allocate" and "free"; resource the C++ resource's name, "" for the default one (memory); value the
    Value it is on, None for an effect on no named one. [] says it touches nothing. Its regions' ops are not
    asked: an op that only passes on their effects answers []. An llvm.call_intrinsic answers [] where LLVM states the
    intrinsic accesses no memory; an llvm.inline_asm that takes a pointer or clobbers memory without has_side_effects
    states nothing."""
    got = _ext[0].effects_list(getattr(op, "operation", op))
    return None if got is None else [(EFFECTS[bit.bit_length() - 1], resource, v) for bit, resource, v in got]


def effects_of(op):
    """Which of EFFECTS `op` states on any value or resource, its regions' included; UNKNOWN when
    it or an op in it states no effects at all."""
    bits = _ext[0].effects_of(getattr(op, "operation", op))
    if bits < 0:
        return UNKNOWN
    return frozenset(name for k, name in enumerate(EFFECTS) if bits >> k & 1)


CrossLaneFold = namedtuple("CrossLaneFold", "combiner fold drops_nan")


def cross_lane_folds(dialect):
    """{combiner op name: CrossLaneFold} the cross-lane unit of the target whose dialect is `dialect` folds a
    reduce by, as the target states them in C++ (its CMakeLists.txt FOLDS); ValueError for no target's."""
    register()
    return {name: CrossLaneFold(name, fold, drops) for name, fold, drops in _ext[0].cross_lane_folds(dialect)}


def cross_lane_fold_type(dialect):
    """The element type that target's cross-lane unit folds, in the current context; None when it folds
    none."""
    from mlir.ir import Context
    register()
    return _ext[0].cross_lane_fold_type(dialect, Context.current)


def is_target_op(op):
    """Is `op` of a target's dialect (the build's registration list of targets)?"""
    register()
    return _ext[0].is_target_op(getattr(op, "operation", op))


def is_view_like(op):
    """Whether `op` is a ViewLikeOpInterface op: its result is a view of its source buffer."""
    return _ext[0].is_view_like(getattr(op, "operation", op))


def bank_view_beside(value, ty):
    """The bank view of `value` as `ty` in the run of bank views of it right after the op that makes it, read from the
    IR, whichever kind made it (a view is the same view); None when that run holds none."""
    return _ext[0].bank_view_beside(value, ty)


def is_bank_view(op):
    """Whether `op` declares the dialect's BankView trait: its source as one lane's bank, its result
    type's strided layout all it states."""
    return _ext[0].is_bank_view(getattr(op, "operation", op))


def is_retyped_view(op):
    """Whether `op` declares the dialect's RetypedView trait: a bank view read as another element type
    in the same descriptor."""
    return _ext[0].is_retyped_view(getattr(op, "operation", op))


def is_memory_effect_free(op):
    """Whether `op` states no memory effect on any value or resource, its regions' included."""
    return _ext[0].is_memory_effect_free(getattr(op, "operation", op))


Loop = namedtuple("Loop", "ivs lbs ubs steps iter_args")
"""What LoopLikeOpInterface states of one loop: its ivs, its bounds (a Value or an int each), and
(iter_arg, init, yielded or None) per iter_arg."""


def loop_like(op):
    """The Loop `op` is, or None when it is no LoopLikeOpInterface loop that states its ivs."""
    o = getattr(op, "operation", op)
    ivs = _ext[0].loop_ivs(o)
    if ivs is None:
        return None
    return Loop(list(ivs), list(_ext[0].loop_bounds(o, 0)), list(_ext[0].loop_bounds(o, 1)),
                list(_ext[0].loop_bounds(o, 2)), list(_ext[0].loop_iter_args(o) or []))


def branch_controls(op):
    """The operands of a RegionBranchOpInterface op that is no loop which pick the region it runs,
    or None when `op` is no such branch."""
    got = _ext[0].branch_controls(getattr(op, "operation", op))
    return None if got is None else list(got)


def is_loop(op):
    """Whether `op` is a LoopLikeOpInterface loop, one that states ivs (loop_like) or not."""
    return bool(_ext[0].is_loop(getattr(op, "operation", op)))


def region_inputs(value):
    """The values that flow into `value`, a block argument of a region or a result of a RegionBranchOpInterface op,
    from the op's entry and its terminators; None when nothing is forwarded into it (a loop's iv)."""
    got = _ext[0].region_inputs(value)
    return None if got is None else list(got)


def terminator_controls(op):
    """The operands of a region terminator forwarded to no successor -- a while's condition -- or
    None when `op` is no RegionBranchTerminatorOpInterface op."""
    got = _ext[0].terminator_controls(getattr(op, "operation", op))
    return None if got is None else list(got)


def view_root(value):
    """The buffer `value` is a view of, through every ViewLikeOpInterface in its memory space."""
    return _ext[0].view_root(value)


def reshape_layout(bases, src_shape, dst_shape):
    """[(in-dim, bases)] of a layout over `src_shape` once reshaped row-major to `dst_shape`: Triton's
    reshapeLayout, which refuses (ValueError) a shape not all powers of two."""
    return _ext[0].reshape_layout(bases, list(src_shape), list(dst_shape))


def operand_number(op, name, k=0):
    """Where the `k`-th operand of ODS argument `name` sits among `op`'s operands: the .td's order,
    and the op's own `operandSegmentSizes` where it has one."""
    from mlir.ir import DenseI32ArrayAttr
    op = getattr(op, "operation", op)
    i = _TABLE.OPERANDS[op.name].index(name)
    if "operandSegmentSizes" not in op.attributes:
        return i + k
    sizes = list(DenseI32ArrayAttr(op.attributes["operandSegmentSizes"]))
    return sum(sizes[:i]) + k


def restated(op, operands=None, attributes=None):
    """A new `op` at the insertion point: each ODS argument `operands` names given those values, the
    attributes updated by `attributes` (None removes one), the segment sizes restated to match."""
    from mlir.ir import DenseI32ArrayAttr, Operation
    op = getattr(op, "operation", op)
    names = _TABLE.OPERANDS[op.name]
    sizes = list(DenseI32ArrayAttr(op.attributes["operandSegmentSizes"]))
    flat, groups = list(op.operands), []
    for k in sizes:
        groups.append(flat[:k])
        flat = flat[k:]
    for name, vals in (operands or {}).items():
        groups[names.index(name)] = list(vals)
    attrs = {a.name: a.attr for a in (op.attributes[k] for k in range(len(op.attributes)))}
    for name, attr in (attributes or {}).items():
        if attr is None:
            attrs.pop(name, None)
        else:
            attrs[name] = attr
    attrs["operandSegmentSizes"] = DenseI32ArrayAttr.get([len(g) for g in groups])
    return Operation.create(op.name, results=[r.type for r in op.results],
                            operands=[v for g in groups for v in g], attributes=attrs,
                            loc=op.location)


def tile_shape(sram_type):
    """The tile a scratchpad buffer of `sram_type` holds, a scalar's being one element -- the one
    definition of that, which a transfer's descriptor and its TOG node both state."""
    from mlir.ir import ShapedType
    return list(ShapedType(sram_type).shape) or [1]


def walked_shape(transfer):
    """The shape one transfer's descriptor walks: its `chunk_sizes` if it has one, else its
    scratchpad tile -- a `subview` narrows what it moves, not what it walks."""
    from mlir.ir import ArrayAttr, IntegerAttr
    op = getattr(transfer, "operation", transfer)
    if "chunk_sizes" in op.attributes:
        return [IntegerAttr(a).value for a in ArrayAttr(op.attributes["chunk_sizes"])]
    return tile_shape(op.opview.sram.type)


def moved_shape(transfer):
    """The shape one transfer moves: what it walks, narrowed to its `subview`.
    prod(moved_shape) is what it signals its semaphore with -- the one definition of that."""
    from mlir.ir import ArrayAttr, DenseI64ArrayAttr
    op = getattr(transfer, "operation", transfer)
    shape = walked_shape(op)
    if "subview" in op.attributes:
        for d, entry in enumerate(ArrayAttr(op.attributes["subview"])):
            lohi = list(DenseI64ArrayAttr(entry))
            if lohi:
                shape[d] = lohi[1] - lohi[0]
    return shape


def direction_attr(direction):
    """The pytorchsim.direction attribute of `direction` (a Direction), in the current context."""
    from mlir.ir import Context
    register()
    return _ext[0].direction_attr(int(direction), Context.current)


def direction_in(attr):
    """The Direction a pytorchsim.direction attribute states, read through the bindings."""
    register()
    return Direction(_ext[0].direction_value(attr))


def direction_of(transfer):
    """The Direction a transfer moves."""
    return direction_in(getattr(transfer, "operation", transfer).attributes["direction"])


def gathers_windows(op):
    """Whether `op` is a pytorchsim.gather whose index is one row, an entry per window, and not an entry per element."""
    from mlir.ir import ShapedType
    op = getattr(op, "operation", op)
    return op.name == GatherOp.OPERATION_NAME and not reads_scalar_index(op) and \
        list(ShapedType(op.operands[1].type).shape) != list(ShapedType(op.operands[2].type).shape)


def reads_scalar_index(op):
    """Whether `op`, a pytorchsim.gather, reads its indices in the scalar instructions' copy of an argument."""
    from mlir.ir import MemRefType
    ty = op.operands[1].type
    return isinstance(ty, MemRefType) and ty.memory_space is None


def gathers_elements(op):
    """Whether `op` is a pytorchsim.gather of an element per index, from a tile of one dimension, of any length, or
    by the scalar instructions' copy of the indices."""
    from mlir.ir import ShapedType
    op = getattr(op, "operation", op)
    return op.name == GatherOp.OPERATION_NAME and not gathers_windows(op) and (
        reads_scalar_index(op) or ShapedType(op.operands[1].type).rank == 1)


def is_load(transfer):
    """Whether a transfer moves DRAM into the scratchpad: the one definition every pass shares, so
    a load and a store are told apart in a single place."""
    return direction_of(transfer) is Direction.load


def is_async(transfer):
    """Whether a transfer is async: it signals its semaphore and a wait, not the transfer, waits for it."""
    from mlir.ir import BoolAttr, IntegerAttr
    attrs = getattr(transfer, "operation", transfer).attributes
    if "async" not in attrs:
        return False
    try:
        return BoolAttr(attrs["async"]).value
    except (TypeError, ValueError):
        return bool(IntegerAttr(attrs["async"]).value)


def transfer_buffers(transfer):
    """The root of every buffer `transfer` touches, each once: its tile, its DRAM and its gather indices. One whose
    indices are pointers (DRAM_ARG_POINTER_TILE) may reach every buffer its function was handed."""
    from mlir.ir import IntegerAttr, MemRefType, UnrankedMemRefType
    op = getattr(transfer, "operation", transfer)
    tx = op.opview
    found = [tx.sram, tx.dram]
    if IntegerAttr(tx.dram_arg).value == DRAM_ARG_POINTER_TILE:
        func = op.parent
        while func.name != "func.func":
            func = func.parent
        found += [a for a in func.regions[0].blocks[0].arguments
                  if isinstance(a.type, (MemRefType, UnrankedMemRefType))]
    if tx.gather_indices is not None:
        found.append(tx.gather_indices)
    return list(dict.fromkeys(view_root(v) for v in found))


def is_load_kind(direction):
    """Whether a Direction names a load -- for a transfer not built yet; else is_load."""
    return direction is Direction.load


def stated_attributes(op_name):
    """Every attribute ODS lets `op_name` state of itself, with the segment sizes a variadic op
    carries -- what is NOT one of these was put there by a pass."""
    return frozenset(_TABLE.ATTRIBUTES[op_name]) | {"operandSegmentSizes"}


AXIS_NUMBERS = "a list of axis numbers"
AXIS_NUMBER = "one axis number"
PER_TILE_AXIS = "one entry per tile axis"
BASIS_PER_TILE_AXIS = "one digit list per tile axis"

BasisElement = namedtuple("BasisElement", "radix stride modulus phase")
"""One basis element of a `delinearize` axis: its radix (0 for the outermost, the rest of the axis), the DRAM
stride a unit of it steps, and a modulus W > 0 with the phase it starts at when it wraps."""
BASIS_ELEMENT_FIELDS = len(BasisElement._fields)


def delinearization_basis(entry):
    """One `delinearize` entry -- a flat list of basis element records, outer to inner -- as its Digits."""
    vals = list(entry)
    return tuple(BasisElement(*vals[k:k + BASIS_ELEMENT_FIELDS]) for k in range(0, len(vals), BASIS_ELEMENT_FIELDS))


def delinearization_entry(basis):
    """The `delinearize` entry stating `basis`: their records flattened, outer to inner."""
    return [x for d in basis for x in d]


def delinearized_offset(basis, i):
    """The DRAM offset, from dram_offset, of coordinate `i` of an axis cut into `basis`: `i` split
    mixed-radix, a basis element j adding j*stride, or (phase + j*stride) mod W - phase when it wraps."""
    total = 0
    for d in reversed(basis):
        j, i = (i % d.radix, i // d.radix) if d.radix else (i, 0)
        total += ((d.phase + j * d.stride) % d.modulus - d.phase if d.modulus
                  else j * d.stride)
    return total

PER_AXIS = {
    "dram_strides": PER_TILE_AXIS,
    "bounded_dims": AXIS_NUMBERS,
    "dyn_stride_axes": AXIS_NUMBERS,
    "gather_dim": AXIS_NUMBER,
    "chunk_sizes": PER_TILE_AXIS,
    "delinearize": BASIS_PER_TILE_AXIS,
    "subview": PER_TILE_AXIS,
}
_unknown = set(PER_AXIS) - set(_TABLE.ATTRIBUTES[TransferOp.OPERATION_NAME])
if _unknown:
    raise ImportError(f"PER_AXIS names {sorted(_unknown)}, which the transfer's "
                      f"ODS does not declare")



def renumbered_per_axis(op, groups, shape):
    """`op`'s per-axis attributes restated, without touching `op`, for new axes each a group of old
    ones: a per-tile entry is the group's last axis of size > 1 (its first if none), as collapse_shape
    strides it, a cut its movers' basis elements joined; an axis named by number must be its group's only mover."""
    from mlir.ir import ArrayAttr, DenseI64ArrayAttr, IntegerAttr, IntegerType
    i64 = IntegerType.get_signless(64)
    rep = [next((d for d in reversed(g) if shape[d] != 1), g[0]) for g in groups]
    alone = {d: k for k, g in enumerate(groups) for d in g
             if all(shape[e] == 1 for e in g if e != d)}

    def axis(name, d):
        if d not in alone:
            raise NotImplementedError(
                f"{name} names tile axis {d}, which this rewrite peels, drops or folds with "
                f"another axis that moves, so no new axis is axis {d} alone: {op}")
        return alone[d]

    out = {}
    for name, kind in PER_AXIS.items():
        if name not in op.attributes:
            continue
        got = op.attributes[name]
        if kind == AXIS_NUMBERS:
            out[name] = ArrayAttr.get(
                [IntegerAttr.get(i64, axis(name, IntegerAttr(a).value)) for a in ArrayAttr(got)])
        elif kind == AXIS_NUMBER:
            out[name] = IntegerAttr.get(i64, axis(name, IntegerAttr(got).value))
        elif kind == BASIS_PER_TILE_AXIS:
            continue
        elif kind == PER_TILE_AXIS:
            try:
                vals = list(DenseI64ArrayAttr(got))
                out[name] = DenseI64ArrayAttr.get([vals[r] for r in rep])
            except (TypeError, ValueError):
                items = list(ArrayAttr(got))
                out[name] = ArrayAttr.get([items[r] for r in rep])
        else:
            raise RuntimeError(f"a per-axis kind nothing renumbers: {name}: {kind}")
    _renumber_delinearization(op, groups, shape, out)
    return out


def _renumber_delinearization(op, groups, shape, out):
    """The `delinearize` of the new axes into `out`, None when no new axis is cut: each new axis's basis elements
    are its old movers' concatenated (_collapsed_basis), a plain stride being one affine basis element."""
    from mlir.ir import ArrayAttr, DenseI64ArrayAttr, IntegerAttr
    rank = max(len(shape), 1)
    delinearize = ([delinearization_basis(DenseI64ArrayAttr(a)) for a in ArrayAttr(op.attributes["delinearize"])]
           if "delinearize" in op.attributes else [()] * rank)
    stride = [IntegerAttr(a).value for a in ArrayAttr(op.attributes["dram_strides"])]
    entries = [_collapsed_basis(op, g, shape, stride, delinearize) for g in groups]
    if any(entries):
        out["delinearize"] = ArrayAttr.get([DenseI64ArrayAttr.get(delinearization_entry(e)) for e in entries])
    elif "delinearize" in op.attributes:
        out["delinearize"] = None


def _collapsed_basis(op, g, shape, stride, delinearize):
    """The basis elements of one new axis standing for old axes `g`: each mover's (its outermost radix
    made its share of its size), outer to inner, DRAM-contiguous neighbours merged; () when
    that leaves one affine basis element. A cut unit axis folded with another must add 0 at its coordinate."""
    import math
    movers = [d for d in g if shape[d] != 1]
    if len(g) > 1 and any(delinearize[d] and delinearized_offset(delinearize[d], 0) for d in g if d not in movers):
        raise NotImplementedError(
            f"a unit axis whose cut offsets its only coordinate is folded with another, and the "
            f"new axis's digits cannot state that offset: {op}")
    if not movers:
        return delinearize[g[0]]
    out = []
    for k, d in enumerate(movers):
        ds = list(delinearize[d]) or [BasisElement(0, stride[d], 0, 0)]
        if k:
            inner = math.prod(x.radix for x in ds[1:])
            if shape[d] % inner:
                raise NotImplementedError(
                    f"tile axis {d} of extent {shape[d]} is cut into inner digits of "
                    f"{inner}, which do not divide it, so it is no digit of the new axis: {op}")
            ds[0] = ds[0]._replace(radix=shape[d] // inner)
        out += ds
    merged = [out[0]]
    for x in out[1:]:
        p = merged[-1]
        if not p.modulus and not x.modulus and p.stride == x.radix * x.stride:
            merged[-1] = BasisElement(p.radix * x.radix, x.stride, 0, 0)
        else:
            merged.append(x)
    return () if len(merged) == 1 and not merged[0].modulus else tuple(merged)


def renumber_per_axis(op, groups, shape):
    """Write renumbered_per_axis(op, groups, shape) onto `op`, removing what it drops."""
    for name, attr in renumbered_per_axis(op, groups, shape).items():
        if attr is None:
            del op.attributes[name]
        else:
            op.attributes[name] = attr


POINTER_TILE_BASE = 8
"""Where a DRAM_ARG_POINTER_TILE transfer counts its indices from. NOT 0: the DMA reads a
DRAM address of 0 as "outside the subview, fill"; 8 is past it and a multiple of every width."""


register()

DRAM_ARG_POINTER_TILE = _ext[0].DRAM_ARG_POINTER_TILE
"""The `dram_arg` of a transfer whose gather indices are pointers: its `dram` operand is only one of the arguments
they may point into (transfer_buffers)."""
