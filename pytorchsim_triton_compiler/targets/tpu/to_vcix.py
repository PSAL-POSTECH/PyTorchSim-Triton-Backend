"""to_vcix: the TPU's unit ops (pytorchsim_tpu) as the VCIX instructions they are, an encoder an op in
TO_VCIX, which convert-to-vcix applies; opcodes and immediates are the Coprocessor model's."""

# The MXU's immediate bits beside the operand format (examples/tpu/mxu.hpp).
SECOND = 4      # a vmatprep of an input, not of weights; a vpop of the upper columns
ADD = 8         # a vpop that adds the next array's rows (vpop.add of mxu0 and mxu1)
LATCH = 4       # a vmatmul that first makes the staged weights the active
XPOSE = 4       # a vmatpush whose weights are transposed (vmatpush.xpose): a lane a depth, a register's rows columns
FIRST_HALF, SECOND_HALF = 0x08, 0x10    # which half of the depth (of the columns, transposed) a vmatpush stages
# The discardable unit attribute lower_matmul sets on a transposed mxu.push.
TRANSPOSED_ATTR = "pytorchsim_tpu.transposed"
# An mxu op's `format` is the immediate's [1:0], with E5M2_RD set for the E5M2 of format 2: that bit is the
# instruction's rd[4] (rd[3:0] the array), the immediate having no bit left for it.
FORMAT_BITS, E5M2_RD = 0x3, 0x10

# Each XLU move's push and pop by its (pre, XU, post) setting, the SIMM5 (pre << 3) | (XU << 2) | post, a
# reduce's pop by 0; each reduce kind by the field xlu_push_reduce takes.
RPU_BYPASS, RPU_REPLICATE, RPU_ARBITRARY = 0, 1, 2
XLU_FIELDS = {"permute": (RPU_ARBITRARY, 0, RPU_BYPASS), "gather": (RPU_BYPASS, 1, RPU_REPLICATE),
              "transpose": (RPU_BYPASS, 1, RPU_BYPASS)}
XLU_REDUCE_FIELD = {"max": 0, "sum": 1, "min": 2}
# xlu_push_reduce's field: [3] the unit (xlu0 or xlu1), LAST_FOLD the push closes its tile (examples/tpu/xlu.hpp).
LAST_FOLD = 0x10

# An xlu_push's rd: its unit at [3:0], LAST_RD set on the push that closes its tile (examples/tpu/xlu.hpp).
XLU_LAST_RD = 0x10

# Each SFU function's sf.vc.v.iv (opcode, imm), and each EUP function's sfu_push field at 11:7 (examples/tpu/sfu.hpp
# PUSHED).
SFU_ENCODINGS = {"exp": (3, 0), "erf": (0, 0), "tanh": (1, 0), "sin": (2, 0), "cos": (2, 1), "log": (2, 2),
                 "atan": (2, 3)}
SFU_OP = "pytorchsim_tpu.sfu."      # the SFU function fn's dialect op is SFU_OP + fn
# Each MISC compute op's instruction (examples/tpu/misc.hpp:24-42): its VCIX dialect op, opcode, and the field at
# 19:15 the model tells it apart by (None: none). The op MISC_OP + name.
MISC_ENCODINGS = {"lane_idx": ("vcix.v.i", 0, None), "pack": ("vcix.v.sv", 2, None),
                  "unpack_lo": ("vcix.v.iv", 2, 8), "unpack_hi": ("vcix.v.iv", 2, 9),
                  "unpack_b11": ("vcix.v.iv", 2, 10),
                  "minimum": ("vcix.v.sv", 0, None), "maximum": ("vcix.v.sv", 1, None)}
MISC_OP = "pytorchsim_tpu.misc."
EUP_ENCODINGS = {"exp2": 0, "erf": 1, "tanh": 2, "sin": 3, "cos": 4, "log": 5, "atan": 6}
EUP_PUSH, EUP_POP = "pytorchsim_tpu.eup.push", "pytorchsim_tpu.eup.pop"
MXU_PREP, MXU_PUSH = "pytorchsim_tpu.mxu.prep", "pytorchsim_tpu.mxu.push"
MXU_MATMUL, MXU_POP = "pytorchsim_tpu.mxu.matmul", "pytorchsim_tpu.mxu.pop"
XLU_PUSH, XLU_POP = "pytorchsim_tpu.xlu.push", "pytorchsim_tpu.xlu.pop"
XLU_SET_PATTERN, XLU_PUSH_REDUCE = "pytorchsim_tpu.xlu.set_pattern", "pytorchsim_tpu.xlu.push_reduce"

# Each unit op's instruction, as its encoder (TO_VCIX) writes it: the VCIX dialect op of its form ('vcix.<form>',
# sf.vc.<form>), its opcode, and the fields the op's name alone fixes ({}: its attributes set them). Every encoder
# takes its form and opcode from here; the generic unit scheduler, which runs before convert-to-vcix, reads here which
# instruction a unit op becomes (generic_sched.scheduler.Sched.clash).
INSTRUCTIONS = {
    **{MISC_OP + name: (form, opcode, {} if imm is None else {"imm": imm})
       for name, (form, opcode, imm) in MISC_ENCODINGS.items()},
    **{SFU_OP + fn: ("vcix.v.iv", opcode, {"imm": imm}) for fn, (opcode, imm) in SFU_ENCODINGS.items()},
    EUP_PUSH: ("vcix.vv", 3, {}),
    EUP_POP: ("vcix.v.x", 3, {}),
    MXU_MATMUL: ("vcix.iv", 0, {}),
    MXU_PUSH: ("vcix.iv", 1, {}),
    MXU_PREP: ("vcix.iv", 2, {}),
    MXU_POP: ("vcix.v.i", 2, {}),
    XLU_PUSH: ("vcix.iv", 3, {}),
    XLU_POP: ("vcix.v.i", 1, {}),
    XLU_SET_PATTERN: ("vcix.ivv", 3, {}),
    XLU_PUSH_REDUCE: ("vcix.ivv", 2, {}),
}


def _int_attr(bits, value):
    import mlir.ir as ir
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(bits), value)


def _int(attr):
    import mlir.ir as ir
    return ir.IntegerAttr(attr).value


def _bool(attr):
    import mlir.ir as ir
    return ir.BoolAttr(attr).value


def _str(attr):
    import mlir.ir as ir
    return ir.StringAttr(attr).value


def _simm5(field):
    """The field at 19:15 as the signed 5-bit immediate the op carries: bit 4 set reads negative."""
    return field - 32 if field & 0x10 else field


def _xlu_mode_imm(mode):
    if mode == "reduce":
        return 0
    pre, xu, post = XLU_FIELDS[mode]
    return _simm5((pre << 3) | (xu << 2) | post)


def _form(op):
    """The VCIX dialect op `op` is written as (INSTRUCTIONS)."""
    return INSTRUCTIONS[op.name][0]


def _opcode(op):
    return INSTRUCTIONS[op.name][1]


def _intrinsic_of(op):
    """The LLVM intrinsic of `op`'s form, for the forms the vcix dialect does not name (sf.vc.<form>.se)."""
    return "llvm.riscv.sf.vc.%s.se" % _form(op)[len("vcix."):]


def _vl_of(ty):
    """A vector type's length, as the i64 an EUP push or pop takes for vl."""
    import mlir.ir as ir
    return _int_attr(64, ir.VectorType(ty).shape[0])


def _length(ty):
    """The length of a 1-D vector type; None for any other."""
    import mlir.ir as ir
    return ir.VectorType(ty).shape[0] if isinstance(ty, ir.VectorType) and ir.VectorType(ty).rank == 1 else None


def _carried(values):
    """`values` as a vcix op takes them: a vector in the unit's vector (vcix.to_unit), its vl operand
    saying how much of it counts -- llama4's RMSNorm folds 40 words a lane across the lanes."""
    from ...passes.utils.vcix import to_unit
    return [to_unit(v, _length(v.type)) if _length(v.type) else v for v in values]


def _unit_types_of(types):
    """`types` with each vector type the unit's vector of its length (vcix.unit_vector)."""
    import mlir.ir as ir
    from ...passes.utils.vcix import unit_vector
    return [ir.VectorType.get([unit_vector(_length(t))], ir.VectorType(t).element_type) if _length(t) else t
            for t in types]


def _unit_types(results):
    return _unit_types_of([r.type for r in results])


def _replace_results(op, new):
    """`op`'s results taken from `new`'s, each cut back from the unit's vector (vcix.from_unit)."""
    from ...passes.utils.vcix import from_unit
    for old, got in zip(op.results, new.results):
        old.replace_all_uses_with(from_unit(got, _length(old.type)) if _length(old.type) else got)
    op.erase()


def _replace(op, name, attrs, operands=None):
    """`op` replaced by a `name` op of its operands (or `operands`) and result types, with `attrs`."""
    import mlir.ir as ir
    new = ir.Operation.create(name, results=_unit_types(op.results),
                              operands=_carried(list(op.operands) if operands is None else operands),
                              attributes=attrs)
    _replace_results(op, new)


def _const(attr, ty=None):
    import mlir.ir as ir
    return ir.Operation.create("arith.constant", results=[ty or ir.IntegerType.get_signless(64)],
                               attributes={"value": attr}).result


def _intrinsic(op, intrin, operands, results=()):
    """`op` replaced by llvm.call_intrinsic `intrin` of `operands`, a form the vcix dialect does not name."""
    import mlir.ir as ir
    operands = _carried(operands)
    new = ir.Operation.create("llvm.call_intrinsic", results=_unit_types_of(results), operands=operands,
                              attributes={
        "intrin": ir.StringAttr.get(intrin), "op_bundle_sizes": ir.DenseI32ArrayAttr.get([]),
        "operandSegmentSizes": ir.DenseI32ArrayAttr.get([len(operands), 0])})
    _replace_results(op, new)


def _lane_idx(op):
    form, opcode, _ = MISC_ENCODINGS["lane_idx"]
    _replace(op, form, {"opcode": _int_attr(64, opcode), "rs2": _int_attr(64, 0), "imm": _int_attr(64, 0)})


def _misc(name):
    """MISC: the bf16 pack (sf.vc.v.vv) and its unpacks (sf.vc.v.iv, the field the half), the f32 minimum and
    maximum that carry a NaN (sf.vc.v.vv): MISC_ENCODINGS (examples/tpu/misc.hpp)."""
    form, opcode, imm = MISC_ENCODINGS[name]
    if imm is None:
        return lambda op: _replace(op, form, {"opcode": _int_attr(64, opcode)})
    return lambda op: _replace(op, form, {"opcode": _int_attr(64, opcode), "imm": _int_attr(32, imm)})


def _sfu(op):
    """SFU: the special function's sf.vc.v.iv, its opcode and field SFU_ENCODINGS's (INSTRUCTIONS)."""
    _replace(op, _form(op), {"opcode": _int_attr(64, _opcode(op)), "imm": _int_attr(32, INSTRUCTIONS[op.name][2]["imm"])})


def _eup_push(op):
    """EUP (the v6e's, examples/tpuv6e): sfu_push is sf.vc.vv opcode 3 reading vs2, its 11:7 immediate the
    function (EUP_FUNCTION, 2^x unsaid), vl the vector's length."""
    from .lower_vector_functions import EUP_FUNCTION
    x = op.operands[0]
    fn = _str(op.attributes[EUP_FUNCTION]) if EUP_FUNCTION in op.attributes else "exp2"
    if fn not in EUP_ENCODINGS:
        raise NotImplementedError(f"{EUP_FUNCTION} {fn!r}: the EUP computes {sorted(EUP_ENCODINGS)}: {op}")
    opcode, field, vl = _const(_int_attr(64, _opcode(op))), _const(_int_attr(64, EUP_ENCODINGS[fn])), _const(_vl_of(x.type))
    _intrinsic(op, _intrinsic_of(op), [opcode, field, x, x, vl])


def _eup_pop(op):
    """sfu_pop is sf.vc.v.x opcode 3 writing vd."""
    ty = op.results[0].type
    opcode, none, vl = _const(_int_attr(64, _opcode(op))), _const(_int_attr(64, 0)), _const(_vl_of(ty))
    _intrinsic(op, _intrinsic_of(op), [opcode, none, none, vl], [ty])


def _mxu(imm):
    """MXU (examples/tpu/mxu.hpp): vmatmul, vmatpush, vmatprep are sf.vc.iv opcodes 0, 1, 2 (INSTRUCTIONS); each
    immediate is the operand format with the instruction's own bits beside it, rd array 0 and E5M2_RD for an E5M2."""
    return lambda op: _replace(op, _form(op), {"opcode": _int_attr(64, _opcode(op)), "imm": _int_attr(64, imm(op)),
                                               "rd": _int_attr(64, (_int(op.attributes["format"]) & E5M2_RD)
                                                               | _array(op))})


def _mxu_pop(op):
    """vpop is sf.vc.v.i opcode 2, the upper columns' with SECOND, its format (0 singles, 1 int32) beside it, ADD
    with the next array's rows added (vpop.add), the array in rs2."""
    imm = (_int(op.attributes["format"]) & FORMAT_BITS) | (SECOND if _bool(op.attributes["upper"]) else 0)
    if "add" in op.attributes:
        imm |= ADD
    _replace(op, _form(op), {"opcode": _int_attr(64, _opcode(op)), "imm": _int_attr(64, imm), "rs2": _int_attr(64, _array(op))})


def _array(op):
    """The array a unit op is for: its `array`, else 0 (rd[3:0] of sf.vc.iv, rs2 of sf.vc.v.i)."""
    return _int(op.attributes["array"]) if "array" in op.attributes else 0


def _xlu_push(op):
    """XLU (examples/tpu/xlu.hpp): xlu_push is sf.vc.iv opcode 3, carrying the pass's (pre, XU, post) bits; rd its
    `unit` (else 0), with XLU_LAST_RD when it is the `last` push of its tile."""
    imm = _xlu_mode_imm(_str(op.attributes["mode"]))
    rd = _unit(op) | (XLU_LAST_RD if "last" in op.attributes else 0)
    _replace(op, _form(op), {"opcode": _int_attr(64, _opcode(op)), "imm": _int_attr(64, imm), "rd": _int_attr(64, rd)})


def _xlu_pop(op):
    """xlu_pop is sf.vc.v.i opcode 1, with the push's bits; rs2 its `unit` (else 0)."""
    imm = _xlu_mode_imm(_str(op.attributes["mode"]))
    _replace(op, _form(op), {"opcode": _int_attr(64, _opcode(op)), "imm": _int_attr(64, imm),
                             "rs2": _int_attr(64, _unit(op))})


def _xlu_set_pattern(op):
    """xlu_set_pattern is sf.vc.ivv opcode 3."""
    lanes, vl = op.operands
    opcode, none = _const(_int_attr(64, _opcode(op))), _const(_int_attr(64, 0))
    _intrinsic(op, _intrinsic_of(op), [opcode, lanes, lanes, none, vl])


def _unit(op):
    """The XLU a cross-lane op is for: its `unit`, else 0."""
    return _int(op.attributes["unit"]) if "unit" in op.attributes else 0


def _xlu_push_reduce(op):
    """xlu_push_reduce is sf.vc.ivv opcode 2, its immediate the reduce kind, the unit at [3] and LAST_FOLD where
    the push closes its tile."""
    import mlir.ir as ir
    w, vl = op.operands
    vt = ir.VectorType(w.type)
    opcode = _const(_int_attr(64, _opcode(op)))
    zero = _const(ir.DenseElementsAttr.get_splat(vt, ir.IntegerAttr.get(vt.element_type, 0)), w.type)
    last = LAST_FOLD if "last" in op.attributes else 0
    field = XLU_REDUCE_FIELD[_str(op.attributes["kind"])] | _unit(op) << 3 | last
    kind = _const(_int_attr(64, _simm5(field)))
    _intrinsic(op, _intrinsic_of(op), [opcode, zero, w, kind, vl])


def _prep_imm(op):
    return (_int(op.attributes["format"]) & FORMAT_BITS) | (SECOND if _bool(op.attributes["input"]) else 0)


def _push_imm(op):
    half = SECOND_HALF if _bool(op.attributes["second_half"]) else FIRST_HALF
    xpose = XPOSE if TRANSPOSED_ATTR in op.attributes else 0
    return _simm5((_int(op.attributes["format"]) & FORMAT_BITS) | half | xpose)


def _matmul_imm(op):
    return (_int(op.attributes["format"]) & FORMAT_BITS) | (LATCH if _bool(op.attributes["latch"]) else 0)


#: unit op name -> its encoder, which replaces the op where it stands.
TO_VCIX = {
    MISC_OP + "lane_idx": _lane_idx,
    **{MISC_OP + name: _misc(name) for name in MISC_ENCODINGS if name != "lane_idx"},
    **{SFU_OP + fn: _sfu for fn in SFU_ENCODINGS},
    EUP_PUSH: _eup_push,
    EUP_POP: _eup_pop,
    MXU_PREP: _mxu(_prep_imm),
    MXU_PUSH: _mxu(_push_imm),
    MXU_MATMUL: _mxu(_matmul_imm),
    MXU_POP: _mxu_pop,
    XLU_PUSH: _xlu_push,
    XLU_POP: _xlu_pop,
    XLU_SET_PATTERN: _xlu_set_pattern,
    XLU_PUSH_REDUCE: _xlu_push_reduce,
}
if set(TO_VCIX) != set(INSTRUCTIONS):
    raise ValueError("to_vcix: an encoder with no instruction, or an instruction with no encoder: %s"
                     % sorted(set(TO_VCIX) ^ set(INSTRUCTIONS)))
