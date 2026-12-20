"""lower_packed_access: a bf16 vector loaded and only widened to f32, or cast from f32 and stored, as 32-bit
words through the Misc unit's unpack and pack: no 16-bit vtype for the access, so no e32/e16 vsetvli each trip."""

from ...passes.utils.ir_utils import walk
from ...passes.utils.vcix import bitcast, from_unit, to_unit, unit_vector
from .pytorchsim_tpu import MiscPackOp, MiscUnpackHiOp, MiscUnpackLoOp
from ...passes import pass_name  # noqa: E402

NAME = pass_name(__name__)

MARKERS = ("affine.vector_load", "affine.vector_store")


def run(module, **_):
    """Each bf16 store, then each bf16 load, rewritten where it stands."""
    for st in [o for o in walk(module.operation) if o.name == "affine.vector_store"]:
        _rewrite_bf16_store(st)
    for ld in [o for o in walk(module.operation) if o.name == "affine.vector_load"]:
        _rewrite_bf16_load(ld)
    return module


# The misc unit's bf16 pack (misc.pack, as the v6e's vpack takes two registers) and its unpack
# (misc.unpack_lo, misc.unpack_hi: the first / last vl of 2 * vl bf16 as f32).


def _word_view(mem, so, mt):
    """`mem` (bf16, last dim unit-stride and whole words) as 32-bit words: the same bytes, its type alone."""
    from mlir.ir import IntegerType, MemRefType, Operation, StridedLayoutAttr
    from .pack import PACK_OP
    i32 = IntegerType.get_signless(32)
    words = MemRefType.get(list(mt.shape[:-1]) + [mt.shape[-1] // 2], i32,
                           StridedLayoutAttr.get(so[1] // 2, [s // 2 for s in so[0][:-1]] + [1]),
                           mt.memory_space)
    return Operation.create(PACK_OP, results=[words], operands=[mem]).results[0]


def _halves(n):
    """Whether `n` elements go through the pack or unpack as two halves of n // 2."""
    return n >= 2 and n % 2 == 0


def _vl(h):
    from mlir.dialects import arith
    from mlir.ir import IntegerAttr, IntegerType
    i64_ty = IntegerType.get_signless(64)
    return arith.ConstantOp(i64_ty, IntegerAttr.get(i64_ty, h)).result


def _packable(mem, amap, n):
    """(strides, offset) of a bf16 buffer whose last dim the words can halve, read at identity indices."""
    from mlir.ir import AffineMap, MemRefType, ShapedType
    from ...passes.utils.ir_utils import strides_and_offset
    mt = MemRefType(mem.type)
    so = strides_and_offset(mem)
    dyn = ShapedType.get_dynamic_stride_or_offset()
    if (not _halves(n) or so is None or dyn in list(so[0]) + [so[1]] or so[0][-1] != 1 or so[1] % 2
            or any(s % 2 for s in so[0][:-1]) or mt.shape[-1] % 2
            or amap != AffineMap.get_identity(len(mt.shape))):
        return None
    return so


def _rewrite_bf16_load(ld):
    """A bf16 vector loaded and only widened to f32 becomes words loaded and the two halves through the
    unpack, the f32 put end to end: no 16-bit vtype for the load and the widening."""
    from mlir.ir import (AffineMapAttr, BF16Type, DenseI64ArrayAttr, F32Type, InsertionPoint,
                         IntegerType, MemRefType, Operation, VectorType)
    val, mem = ld.results[0], ld.operands[0]
    vt = VectorType(val.type)
    users = [u.owner for u in val.uses]
    if (len(vt.shape) != 1 or not isinstance(vt.element_type, BF16Type) or not users
            or any(getattr(u, "name", None) != "arith.extf"
                   or not isinstance(VectorType(u.results[0].type).element_type, F32Type)
                   for u in users)):
        return
    n = vt.shape[0]
    so = _packable(mem, AffineMapAttr(ld.attributes["map"]).value, n)
    if so is None:
        return
    mt = MemRefType(mem.type)
    i32 = IntegerType.get_signless(32)
    half = VectorType.get([n // 2], i32)
    f32h, f32 = VectorType.get([n // 2], F32Type.get()), VectorType.get([n], F32Type.get())
    with InsertionPoint(ld):
        view = _word_view(mem, so, mt)
        # The last index is a whole word's (an even element, at an identity map): halved by a shift,
        # not by affine's floordiv, which lowers to a signed division each trip.
        from mlir.dialects import arith
        from ...passes.utils.ir_utils import const_index, transfer_read, zero_of
        idx = list(ld.operands[1:])
        idx[-1] = arith.ShRUIOp(idx[-1], const_index(1)).result
        w = transfer_read(half, view, idx, zero_of(i32), True)
        h = n // 2
        unit = VectorType.get([unit_vector(h)], i32)
        w, vl = to_unit(w, h), _vl(h)
        lo = from_unit(MiscUnpackLoOp(unit, w, vl).result, h)
        hi = from_unit(MiscUnpackHiOp(unit, w, vl).result, h)
        wide = Operation.create("vector.shuffle", results=[f32], operands=[bitcast(lo, f32h), bitcast(hi, f32h)],
                                attributes={"mask": DenseI64ArrayAttr.get(list(range(n)))}).results[0]
    for u in users:
        u.results[0].replace_all_uses_with(wide)
        u.erase()
    ld.erase()


def _rewrite_bf16_store(st):
    """An f32 vector cast to bf16 and stored becomes the two halves through the pack, stored as
    32-bit words: no 16-bit vtype for the cast and the store, so no e32/e16 vsetvli each trip."""
    from mlir.dialects import vector
    from mlir.ir import (AffineMap, AffineMapAttr, BF16Type, F32Type, InsertionPoint, IntegerType,
                         MemRefType, Operation, ShapedType, StridedLayoutAttr, VectorType)
    from ...passes.utils.ir_utils import strides_and_offset
    from .pack import PACK_OP
    val, mem = st.operands[0], st.operands[1]
    cast = getattr(val.owner, "name", None) == "arith.truncf" and val.owner
    if not cast or len(list(val.uses)) != 1:
        return
    vt, src = VectorType(val.type), VectorType(cast.operands[0].type)
    mt = MemRefType(mem.type)
    n = vt.shape[0] if len(vt.shape) == 1 else 0
    if not (isinstance(vt.element_type, BF16Type) and isinstance(src.element_type, F32Type)
            and _halves(n)):
        return
    so = strides_and_offset(mem)
    dyn = ShapedType.get_dynamic_stride_or_offset()
    amap = AffineMapAttr(st.attributes["map"]).value
    if (so is None or dyn in list(so[0]) + [so[1]] or so[0][-1] != 1 or so[1] % 2
            or any(s % 2 for s in so[0][:-1]) or mt.shape[-1] % 2
            or amap != AffineMap.get_identity(len(mt.shape))):
        return
    i32 = IntegerType.get_signless(32)
    half = VectorType.get([n // 2], i32)
    words = MemRefType.get(list(mt.shape[:-1]) + [mt.shape[-1] // 2], i32,
                           StridedLayoutAttr.get(so[1] // 2, [s // 2 for s in so[0][:-1]] + [1]),
                           mt.memory_space)
    with InsertionPoint(st):
        x = cast.operands[0]
        f32h = VectorType.get([n // 2], src.element_type)
        lo = vector.ExtractStridedSliceOp(f32h, x, [0], [n // 2], [1]).result
        hi = vector.ExtractStridedSliceOp(f32h, x, [n // 2], [n // 2], [1]).result
        h = n // 2
        unit = VectorType.get([unit_vector(h)], i32)
        got = from_unit(MiscPackOp(unit, to_unit(bitcast(lo, half), h), to_unit(bitcast(hi, half), h),
                                    vl=_vl(h)).result, h)
        view = Operation.create(PACK_OP, results=[words], operands=[mem]).results[0]
        # The last index is a whole word's (an even element, at an identity map): halved by a shift,
        # not by affine's floordiv, which lowers to a signed division each trip.
        from mlir.dialects import arith
        from ...passes.utils.ir_utils import const_index, transfer_write
        idx = list(st.operands[2:])
        idx[-1] = arith.ShRUIOp(idx[-1], const_index(1)).result
        transfer_write(got, view, idx, True)
    st.erase()
    cast.erase()
