"""ir_view: how the unit scheduler reads the IR -- which ops are unit instructions, a buffer's root, an access and
the bytes it spans, a value as a linear form. The reading is schedule_unit_instructions' own (its merges, rebases and
hoists read the IR the same way); what is added here is the bytes of an access (_span) and which ops are unit
instructions to the scheduler: the ops to_vcix writes as an instruction of a unit (to_vcix.INSTRUCTIONS) and the
instructions themselves, not an op to_vcix writes as an instruction of the core (pytorchsim_tpu.fp8.convert, Zvfofp8min's)."""
import functools

import mlir.ir as ir

from .....support.ir_utils import producer
from ..schedule_unit_instructions import _access, _is_memref, _linear, _root, _scalar, _uses_in  # noqa: F401

_DYNAMIC = "dynamic"


@functools.lru_cache(maxsize=None)
def _unit_ops():
    from ..to_vcix import INSTRUCTIONS
    return frozenset(INSTRUCTIONS)


def _is_vcix(op):
    """Whether `op` is a unit instruction: a vcix op, or a unit op to_vcix writes as one (to_vcix.INSTRUCTIONS)."""
    return op.name.split(".", 1)[0] == "vcix" or op.name in _unit_ops()


def _is_value(op):
    """An op that takes no buffer and gives a value, outside the units: it moves wherever its operands are defined."""
    return (not _is_vcix(op) and not op.regions and len(op.results) > 0
            and not any(_is_memref(v.type) for v in op.operands)
            and not any(_is_memref(r.type) for r in op.results))


def _span(acc, memo):
    """The bytes an access (`_access`'s (buffer, indices, length, writes); an index may be an int) touches, as one
    interval: (base, terms, start, length) -- base the value they are counted from (`_byte_base`: its views that
    are its own bytes from the first looked through), terms the variable part of the first byte's offset
    ({leaf: bytes per unit} as frozenset; a stride or an offset the type leaves dynamic is a leaf of its own),
    start its constant part, length the bytes from the first element of the run to past its last. From the
    memref type alone: its element width, its strided layout. None when the access is no run of known length,
    the type states no strided layout or an element of no whole byte, or a variable index meets a dynamic stride."""
    v, idx, n, _ = acc
    if n is None:
        return None
    base, shift = _byte_base(v)
    got = _layout_bytes(v.type)
    if got is None:
        return None
    strides, offset, width = got
    terms, start = {}, shift
    for d, (x, st) in enumerate(zip(idx, strides)):
        t, c = ({}, x) if isinstance(x, int) else _linear(x, memo)
        if isinstance(st, int):
            for leaf, k in t.items():
                terms[leaf] = terms.get(leaf, 0) + k * st * width
            start += c * st * width
        elif t:
            return None
        elif c:
            key = (st, v, d)
            terms[key] = terms.get(key, 0) + c
    if isinstance(offset, int):
        start += offset * width
    else:
        terms[(offset, v, None)] = terms.get((offset, v, None), 0) + 1
    last = strides[-1] if strides else 1
    if not isinstance(last, int):
        return None
    length = ((n - 1) * abs(last) + 1) * width
    if last < 0:
        start -= (n - 1) * -last * width
    return base, frozenset((k, c) for k, c in terms.items() if c), start, length


def _layout_bytes(t):
    """(strides, offset, element bytes) of a memref type: a stride or the offset the type leaves dynamic is the
    string _DYNAMIC; None when it states no strided layout or its element is no whole number of bytes."""
    from .....support.ir_utils import strides_and_offset
    try:
        mt = ir.MemRefType(t)
    except (TypeError, ValueError):
        return None
    got = strides_and_offset(mt)
    width = getattr(mt.element_type, "width", None)
    if got is None or not width or width % 8:
        return None
    dyn = ir.ShapedType.get_dynamic_stride_or_offset()
    strides, offset = got
    return ([_DYNAMIC if x == dyn else x for x in strides], _DYNAMIC if offset == dyn else offset, width // 8)


def _byte_base(v):
    """(value, byte shift) an access through `v` counts its bytes from: `v`, or the source of a view (is_view) that
    is that source's own bytes from its first -- both types of static shape and a dense row-major layout of offset
    0, and as many bytes -- looked through as far as such views go. Nothing more is read into a view: one of
    another size or layout is a base of its own (its bytes are not known against its source's)."""
    from .....support.ir_utils import view_source
    while True:
        p = producer(v)
        src = view_source(p) if p is not None else None
        if src is None or not (_dense_bytes(v.type) is not None and _dense_bytes(v.type) == _dense_bytes(src.type)):
            return v, 0
        v = src


def _dense_bytes(t):
    """The bytes of a memref type of static shape and a dense row-major layout of offset 0, else None."""
    got = _layout_bytes(t)
    if got is None:
        return None
    strides, offset, width = got
    shape = list(ir.MemRefType(t).shape)
    if offset != 0 or any(not isinstance(x, int) or x < 0 for x in shape):
        return None
    want, size = [], 1
    for dim in reversed(shape):
        want.append(size)
        size *= dim
    if strides != list(reversed(want)):
        return None
    return size * width
