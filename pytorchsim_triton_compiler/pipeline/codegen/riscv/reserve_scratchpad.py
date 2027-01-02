"""riscv-reserve-scratchpad: the scratchpad reserved in .spad, after pipeline/codegen/to_llvm.py: every scratchpad
global a definition of one lane's share, a scratchpad argument's slot one the driver fills, the bank-top anchor, the
poison when asked, the kernel's code in its section."""

import os


SCRATCHPAD_SECTION = ".spad"
SCRATCHPAD_TOP_SECTION = ".spadtop"
ARGUMENT_SECTION = ".spadargs"
KERNEL_SECTION = "pytorchsim_compute_kernel"
SCRATCHPAD_TOP_SYMBOL = "spad_bank_top"

SCRATCHPAD_POISON_ENV = "PYTORCHSIM_COMPILE_SPAD_POISON"
SCRATCHPAD_POISON_BYTES_SYMBOL = "pytorchsim_spad_poison_bytes"
SCRATCHPAD_POISON_WORD_SYMBOL = "pytorchsim_spad_poison_word"


class ScratchpadReservationRefused(Exception):
    """No storage can be reserved for a global: a compile error, never a bank slice of the wrong
    size."""


def _flatten(ty):
    """(element count, element type, lanes) of a nested `!llvm.array`: its dims are the memref's, so
    its lanes are lanes_of_shape's."""
    from mlir.dialects.llvm import ArrayType
    from ....support.bank_layout import lanes_of_shape
    shape = []
    while isinstance(ty, ArrayType):
        shape.append(ty.num_elements)
        ty = ty.element_type
    numel = 1
    for d in shape:
        numel *= d
    return numel, ty, lanes_of_shape(shape)


def _zero_tile(count, ety):
    from mlir.ir import DenseElementsAttr, FloatAttr, FloatType, IntegerAttr, IntegerType, RankedTensorType
    if isinstance(ety, IntegerType):
        return DenseElementsAttr.get_splat(RankedTensorType.get([count], ety),
                                           IntegerAttr.get(ety, 0))
    if isinstance(ety, FloatType):
        return DenseElementsAttr.get_splat(RankedTensorType.get([count], ety),
                                           FloatAttr.get(ety, 0.0))
    raise ScratchpadReservationRefused(
        f"a scratchpad global of `{ety}` has no zero this pass can write, so it "
        f"would stay an `external` declaration and the link would fail with an "
        f"undefined reference to it. Every tile this compiler banks is an integer or "
        f"a float -- a new element type needs its zero added to _zero_tile.")


def scratchpad_poison():
    """The byte every .spad slot starts as, SCRATCHPAD_POISON_ENV's; 0, the zero _zero_tile writes, when
    it is unset -- a non-zero one shows a kernel reading what nothing wrote."""
    said = os.environ.get(SCRATCHPAD_POISON_ENV, "").strip()
    try:
        got = int(said, 0) if said else 0
    except ValueError:
        got = -1
    if not 0 <= got <= 0xFF:
        raise ScratchpadReservationRefused(f"{SCRATCHPAD_POISON_ENV}={said!r} is not a byte (0 is off)")
    return got


def _poison_tile(count, ety, byte):
    """`count` elements of `ety`, each `byte` in every one of its bytes."""
    import numpy as np
    from mlir.ir import DenseElementsAttr, FloatType, IntegerAttr, IntegerType, RankedTensorType
    width = ety.width
    bits = int.from_bytes(bytes([byte]) * -(-width // 8), "little") & ((1 << width) - 1)
    if isinstance(ety, IntegerType):
        signed = bits - (1 << width) if bits >> (width - 1) else bits
        return DenseElementsAttr.get_splat(RankedTensorType.get([count], ety),
                                           IntegerAttr.get(ety, signed))
    if isinstance(ety, FloatType) and width in (8, 16, 32, 64):
        word = {8: np.uint8, 16: np.uint16, 32: np.uint32, 64: np.uint64}[width]
        return DenseElementsAttr.get(np.full([1], bits, dtype=word), type=ety, shape=[count])
    return _zero_tile(count, ety)


def _mint_the_bank_top_anchor(top):
    """SCRATCHPAD_TOP_SYMBOL in .spadtop, the op made."""
    from mlir.ir import (
        Attribute, DenseElementsAttr, InsertionPoint, IntegerAttr, IntegerType, Operation, RankedTensorType,
        StringAttr, Type, TypeAttr)
    i32 = IntegerType.get_signless(32)
    with InsertionPoint.at_block_begin(top):
        return Operation.create(
            "llvm.mlir.global", results=[], operands=[], regions=1,
            attributes={
                "sym_name": StringAttr.get(SCRATCHPAD_TOP_SYMBOL),
                "global_type": TypeAttr.get(Type.parse("!llvm.array<4 x i32>")),
                "linkage": Attribute.parse("#llvm.linkage<external>"),
                "addr_space": IntegerAttr.get(i32, 0),
                "section": StringAttr.get(SCRATCHPAD_TOP_SECTION),
                "value": DenseElementsAttr.get_splat(
                    RankedTensorType.get([4], i32), IntegerAttr.get(i32, 0))})


def reserve_scratchpad_storage(module, vectorlane, vlen_bits, poison=0, slots=None):
    """Every scratchpad global as a dso_local DEFINITION of ONE lane's share in `.spad` (llc reaches
    it PC-relatively), starting on a vector-register boundary (a whole-register load never straddles
    two), plus the bank-top anchor; every slot `poison` in each byte when it is not 0. Those `slots` names
    ({symbol: elements a lane}), the arguments', go to ARGUMENT_SECTION, unpoisoned: the driver fills them."""
    from mlir.dialects.llvm import ArrayType
    from mlir.ir import Attribute, IntegerAttr, IntegerType, StringAttr, TypeAttr, UnitAttr
    from ....support.bank_layout import SPAD_SPACE, need_per_lane
    top = module.operation.regions[0].blocks[0]
    reserved, slots = [], slots or {}
    for op in [o.operation for o in top.operations
               if o.operation.name == "llvm.mlir.global"
               and IntegerAttr(o.operation.attributes["addr_space"]).value == SPAD_SPACE]:
        name = StringAttr(op.attributes["sym_name"]).value
        numel, elem, lanes = _flatten(TypeAttr(op.attributes["global_type"]).value)
        count = slots.get(name) or need_per_lane(numel, lanes, vectorlane)
        value = _poison_tile(count, elem, poison) if poison and name not in slots else _zero_tile(count, elem)
        if name in slots:
            op.attributes["linkage"] = Attribute.parse("#llvm.linkage<external>")
        op.attributes["global_type"] = TypeAttr.get(ArrayType.get(elem, count))
        op.attributes["value"] = value
        op.attributes["section"] = StringAttr.get(ARGUMENT_SECTION if name in slots else SCRATCHPAD_SECTION)
        op.attributes["dso_local"] = UnitAttr.get()
        op.attributes["alignment"] = IntegerAttr.get(IntegerType.get_signless(64), vlen_bits // 8)
        reserved.append((name, count, elem))
    if reserved:
        anchor = _mint_the_bank_top_anchor(top)
        if poison:
            _mint_the_poisoned_size(top, [r for r in reserved if r[0] not in slots], vlen_bits // 8, anchor, poison)
    return reserved


def place_kernel_code(module):
    """Every function with a body in KERNEL_SECTION."""
    from mlir.ir import StringAttr
    for op in module.operation.regions[0].blocks[0].operations:
        op = op.operation
        if op.name == "llvm.func" and len(op.regions[0].blocks):
            op.attributes["section"] = StringAttr.get(KERNEL_SECTION)


def _mint_the_poisoned_size(top, reserved, align, anchor, byte=0xFF):
    """SCRATCHPAD_POISON_BYTES_SYMBOL (how many bytes from a bank's start the slots reach, each aligned)
    and SCRATCHPAD_POISON_WORD_SYMBOL (`byte` in each of 8), i64s at `anchor`'s linkage: the wrapper's one
    statement that this module is poisoned, and what it refills every lane with before each program."""
    from mlir.ir import InsertionPoint, IntegerAttr, IntegerType, Operation, StringAttr, TypeAttr, UnitAttr
    from ....support.ir_utils import _i64_signed, elem_bytes
    i64 = IntegerType.get_signless(64)
    reach = sum(-(-count * elem_bytes(elem) // align) * align for _, count, elem in reserved)
    word = int.from_bytes(bytes([byte]) * 8, "little")
    with InsertionPoint.at_block_begin(top):
        for name, value in ((SCRATCHPAD_POISON_BYTES_SYMBOL, reach),
                            (SCRATCHPAD_POISON_WORD_SYMBOL, _i64_signed(word))):
            Operation.create(
                "llvm.mlir.global", results=[], operands=[], regions=1,
                attributes={"sym_name": StringAttr.get(name),
                            "global_type": TypeAttr.get(i64),
                            "linkage": anchor.attributes["linkage"],
                            "constant": UnitAttr.get(),
                            "value": IntegerAttr.get(i64, value)})


def poisoned(lowered):
    """Whether the LLVM-dialect module in file `lowered` defines SCRATCHPAD_POISON_BYTES_SYMBOL: the one
    reading of whether its .spad is poisoned, by its symbol table, whatever the environment says now."""
    from ....support.ir_utils import module_facts
    return SCRATCHPAD_POISON_BYTES_SYMBOL in module_facts(lowered)[1]


def share_slots(module, shared):
    """Every read of a symbol of `shared` ({symbol: the symbol whose slot it shares}) that symbol's, its global erased:
    one tensor a kernel takes as two arguments lies in the scratchpad once."""
    from mlir.ir import FlatSymbolRefAttr, StringAttr, WalkResult

    def share(op):
        if op.name == "llvm.mlir.addressof":
            name = FlatSymbolRefAttr(op.attributes["global_name"]).value
            if name in shared:
                op.attributes["global_name"] = FlatSymbolRefAttr.get(shared[name])
        return WalkResult.ADVANCE
    if shared:
        module.operation.walk(share)
        for op in [o.operation for o in module.body.operations if o.operation.name == "llvm.mlir.global"]:
            if StringAttr(op.attributes["sym_name"]).value in shared:
                op.erase()


def run(module, *, vectorlane, subtarget, timing=False, log=None, slots=None, shared=None, **_):
    """Reserve `module`'s scratchpad and return the reservations (`log` gets them). SCRATCHPAD_POISON_ENV is read here
    alone, and never for the timed binary (timing=True), whose data no one reads."""
    share_slots(module, shared)
    reserved = reserve_scratchpad_storage(module, vectorlane, subtarget.vlen_bits,
                                    0 if timing else scratchpad_poison(), slots)
    place_kernel_code(module)
    if log is not None:
        log(f"[codegen] scratchpad reserved for {len(reserved)} global(s): "
            + " ".join(f"{n}={c}x{e}" for n, c, e in reserved))
    return reserved
