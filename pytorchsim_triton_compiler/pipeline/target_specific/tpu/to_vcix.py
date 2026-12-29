"""to_vcix: the TPU's unit ops (pytorchsim_tpu) as the VCIX instructions they are, an encoder an op in
TO_VCIX; the last pass of the target's layer, so 3-target-specific.mlir holds the instructions. Opcodes and
immediates are the Coprocessor model's."""
from ....support.passes import pass_name
from ....support.ir_utils import walk

NAME = pass_name(__name__)

# The MXU's immediate bits beside the operand format (examples/tpu/mxu.hpp).
SECOND = 4      # a vmatprep of an input, not of weights; a vpop of the upper columns
ADD = 8         # a vpop that adds the next array's rows (vpop.add of mxu0 and mxu1)
LATCH = 4       # a vmatmul that first makes the staged weights the active
XPOSE = 4       # a vmatpush of transposed weights (vmatpush.xpose): a lane a depth, a register's rows columns
FIRST_HALF, SECOND_HALF = 0x08, 0x10    # which half of the depth (of the columns, transposed) a vmatpush stages
# An mxu op's `format` is the immediate's [1:0], with E5M2_RD set for the E5M2 of format 2: that bit is the
# instruction's rd[4] (rd[3:0] the array), the immediate having no bit left for it.
FORMAT_BITS, E5M2_RD = 0x3, 0x10

# Each XLU move's push and pop by its (pre, XU, post) setting, the SIMM5 (pre << 3) | (XU << 2) | post, a
# reduce's pop by 0; each reduce kind by the field xlu_push_reduce takes.
RPU_BYPASS, RPU_REPLICATE, RPU_ARBITRARY = 0, 1, 2
XLU_FIELDS = {"permute": (RPU_ARBITRARY, 0, RPU_BYPASS), "gather": (RPU_BYPASS, 1, RPU_REPLICATE),
              "transpose": (RPU_BYPASS, 1, RPU_BYPASS)}
XLU_REDUCE_FIELD = {"max": 0, "sum": 1, "min": 2}
# xlu_push_reduce's field: [3] the unit (xlu0 or xlu1), LAST the push closes its tile, as xlu_push's rd has the unit
# at [3:0] and LAST (examples/tpu/xlu.hpp).
LAST = 0x10

# The masked vmatprep of weights (vmatprep.subr.msk) is sf.vc.xv of this opcode by the operand format; its rs1 the
# rows live (Coprocessor examples/tpu/mxu.hpp PREP_MSK_*).
PREP_MSK_OPCODE = {3: 2, 1: 3, 2: 1}
# The Misc unit's unpack of E4M3B11FNUZ bytes to f32 (vunpack.c.0.f8e4m3b11): sf.vc.v.iv opcode 2, this immediate.
UNPACK_B11_IMM = 10

# Zvfofp8min's converts, by the element types they read: the instruction and the wide side's bits over 8.
FP8_CONVERTS = {"i8": ("vfwcvtbf16.f.f.v", 2), "bf16": ("vfncvtbf16.f.f.w", 2), "f32": ("vfncvt.f.f.q", 4)}
_LMUL = {1: "mf8", 2: "mf4", 4: "mf2", 8: "m1", 16: "m2", 32: "m4", 64: "m8"}

# Each SFU function's sf.vc.v.iv (opcode, imm), and each EUP function's sfu_push field at 11:7 (examples/tpu/sfu.hpp
# PUSHED).
SFU_ENCODINGS = {"exp": (3, 0), "erf": (0, 0), "tanh": (1, 0), "sin": (2, 0), "cos": (2, 1), "log": (2, 2),
                 "atan": (2, 3)}
EUP_ENCODINGS = {"exp2": 0, "erf": 1, "tanh": 2, "sin": 3, "cos": 4, "log": 5, "atan": 6,
                 "reciprocal": 8, "rsqrt": 9}
SFU_OP = "pytorchsim_tpu.sfu."      # the SFU function fn's dialect op is SFU_OP + fn
MISC_OP = "pytorchsim_tpu.misc."
# Each MISC compute op's instruction (examples/tpu/misc.hpp): its VCIX dialect op, opcode, and the field at 19:15 the
# model tells it apart by (None: none). The op MISC_OP + name.
MISC_ENCODINGS = {"lane_idx": ("vcix.v.i", 0, None), "unpack_b11": ("vcix.v.iv", 2, UNPACK_B11_IMM),
                  "minimum": ("vcix.v.sv", 0, None), "maximum": ("vcix.v.sv", 1, None),
                  "pack": ("vcix.v.sv", 2, None), "unpack_lo": ("vcix.v.iv", 2, 8), "unpack_hi": ("vcix.v.iv", 2, 9)}
# The intrinsic to_vcix writes each of those forms by, which says that the instruction touches its registers alone: the
# unit keeps nothing between two. By the VCIX dialect's ops they would keep their place among all units' instructions.
STATELESS = {"vcix.v.i": "llvm.riscv.sf.vc.v.i", "vcix.v.iv": "llvm.riscv.sf.vc.v.iv",
             "vcix.v.sv": "llvm.riscv.sf.vc.v.vv"}
EUP_PUSH, EUP_POP = "pytorchsim_tpu.eup.push", "pytorchsim_tpu.eup.pop"
MXU_PREP, MXU_PREP_MSK = "pytorchsim_tpu.mxu.prep", "pytorchsim_tpu.mxu.prep.msk"
MXU_PUSH, MXU_PUSH_XPOSE = "pytorchsim_tpu.mxu.push", "pytorchsim_tpu.mxu.push.xpose"
MXU_MATMUL, MXU_POP = "pytorchsim_tpu.mxu.matmul", "pytorchsim_tpu.mxu.pop"
XLU_PUSH, XLU_POP = "pytorchsim_tpu.xlu.push", "pytorchsim_tpu.xlu.pop"
XLU_SET_PATTERN, XLU_PUSH_REDUCE = "pytorchsim_tpu.xlu.set_pattern", "pytorchsim_tpu.xlu.push_reduce"

# Each unit op's instruction, as its encoder (TO_VCIX) writes it: the VCIX form ('vcix.<form>', sf.vc.<form>; a form
# the vcix dialect does not name is written as its llvm intrinsic), its opcode (the opcodes, where the op's format
# chooses among them: PREP_MSK_OPCODE), and the fields the op's name alone fixes ({}: its attributes set them). The unit scheduler
# (generic_sched), which runs before this pass, reads here which instruction a unit op becomes; an op of TO_VCIX
# with no entry is no unit's instruction (fp8.convert is Zvfofp8min's and bf16.macc Zvfbfwma's, the core's own).
INSTRUCTIONS = {
    **{MISC_OP + name: (form, opcode, {} if imm is None else {"imm": imm})
       for name, (form, opcode, imm) in MISC_ENCODINGS.items()},
    **{SFU_OP + fn: ("vcix.v.iv", opcode, {"imm": imm}) for fn, (opcode, imm) in SFU_ENCODINGS.items()},
    EUP_PUSH: ("vcix.vv", 3, {}),
    EUP_POP: ("vcix.v.x", 3, {}),
    MXU_MATMUL: ("vcix.iv", 0, {}),
    MXU_PUSH: ("vcix.iv", 1, {}),
    MXU_PUSH_XPOSE: ("vcix.iv", 1, {}),
    MXU_PREP: ("vcix.iv", 2, {}),
    MXU_PREP_MSK: ("vcix.xv", tuple(sorted(set(PREP_MSK_OPCODE.values()))), {}),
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
    from ....support.vcix import to_unit
    return [to_unit(v, _length(v.type)) if _length(v.type) else v for v in values]


def _unit_types_of(types):
    """`types` with each vector type the unit's vector of its length (vcix.unit_vector)."""
    import mlir.ir as ir
    from ....support.vcix import unit_vector
    return [ir.VectorType.get([unit_vector(_length(t))], ir.VectorType(t).element_type) if _length(t) else t
            for t in types]


def _unit_types(results):
    return _unit_types_of([r.type for r in results])


def _replace_results(op, new):
    """`op`'s results taken from `new`'s, each cut back from the unit's vector (vcix.from_unit)."""
    from ....support.vcix import from_unit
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


def _call(intrin, operands, results=()):
    """llvm.call_intrinsic `intrin` of `operands`, a form the vcix dialect does not name."""
    import mlir.ir as ir
    return ir.Operation.create("llvm.call_intrinsic", results=results, operands=operands, attributes={
        "intrin": ir.StringAttr.get(intrin), "op_bundle_sizes": ir.DenseI32ArrayAttr.get([]),
        "operandSegmentSizes": ir.DenseI32ArrayAttr.get([len(operands), 0])})


def _intrinsic(op, intrin, operands, results=()):
    """`op` replaced by _call of the intrinsic, its vectors the unit's."""
    _replace_results(op, _call(intrin, _carried(operands), _unit_types_of(results)))


def _misc(name):
    """MISC (examples/tpu/misc.hpp): the instruction `name` of MISC_ENCODINGS on the op's vectors, `vl` of them."""
    form, opcode, imm = MISC_ENCODINGS[name]

    def encode(op):
        ty, vectors = op.results[0].type, [v for v in op.operands if _length(v.type)]
        vl = op.operands[len(vectors)] if len(vectors) < len(op.operands) else _const(_vl_of(ty))
        fields = [_const(_int_attr(64, k)) for k in ((0, 0) if form == "vcix.v.i" else () if imm is None else (imm,))]
        _intrinsic(op, STATELESS[form], [_const(_int_attr(64, opcode)), *vectors, *fields, vl], [ty])
    return encode


def _unpack_b11(op):
    """misc.unpack_b11: the bytes put first in a vector of words, MISC_ENCODINGS' instruction over `vl` of them, the
    f32 words it writes read back as many."""
    import mlir.ir as ir
    from mlir.dialects import vector
    from ....support.vcix import bitcast, from_unit, unit_vector
    x = op.operands[0]
    n = ir.VectorType(x.type).shape[0]
    u = unit_vector(n)
    i8, i32 = ir.IntegerType.get_signless(8), ir.IntegerType.get_signless(32)
    first = ir.Operation.create("vector.shuffle", results=[ir.VectorType.get([4 * u], i8)], operands=[x, x],
                                attributes={"mask": ir.DenseI64ArrayAttr.get(list(range(n)) + [-1] * (4 * u - n))})
    words = vector.BitCastOp(ir.VectorType.get([u], i32), first.results[0]).result
    form, opcode, imm = MISC_ENCODINGS["unpack_b11"]
    got = _call(STATELESS[form], [_const(_int_attr(64, opcode)), words, _const(_int_attr(64, imm)),
                                  _const(_int_attr(64, n))], [words.type])
    op.results[0].replace_all_uses_with(bitcast(from_unit(got.results[0], n), op.results[0].type))
    op.erase()


def _fp8_convert(op):
    """fp8.convert: Zvfofp8min's instruction (FP8_CONVERTS) under one `vsetvli n` of the 8-bit side (e8, e8alt for
    E5M2), as inline asm over scalable registers; a count that is no power of two padded to one for llc."""
    import mlir.ir as ir
    from mlir.dialects import llvm
    x = op.operands[0]
    n = ir.VectorType(x.type).shape[0]
    insn, ratio = FP8_CONVERTS[str(ir.VectorType(x.type).element_type)]
    out_elt = ir.VectorType(op.results[0].type).element_type
    sew = "e8alt" if "e5m2" in op.attributes else "e8"
    from ....contract import machine
    vscale, eighths = machine.VLEN_BITS // 64, 1
    while vscale * eighths < n:
        eighths *= 2
    if eighths > 64 // ratio:
        raise NotImplementedError(f"an {n}-element {insn} needs LMUL {eighths}/8 on the 8-bit side, and its wide "
                                  f"operand would pass m8: {op}")
    i64 = ir.IntegerType.get_signless(64)
    padded = 1 << (n - 1).bit_length()
    sc = ir.VectorType.get([eighths], ir.VectorType(x.type).element_type, scalable=[True])
    big = ir.Operation.create("llvm.intr.vector.insert", results=[sc],
                              operands=[llvm.PoisonOp(sc).result, _padded(x, padded)],
                              attributes={"pos": ir.IntegerAttr.get(i64, 0)}).results[0]
    out_sc = ir.VectorType.get([eighths], out_elt, scalable=[True])
    asm = f"li t0, {n}\nvsetvli zero, t0, {sew}, {_LMUL[eighths]}, ta, ma\n{insn} $0, $1"
    got = llvm.InlineAsmOp(out_sc, [big], asm, "=&^vr,^vr,~{t0}", has_side_effects=False, asm_dialect=0).res
    out = ir.Operation.create("llvm.intr.vector.extract", results=[ir.VectorType.get([padded], out_elt)],
                              operands=[got], attributes={"pos": ir.IntegerAttr.get(i64, 0)}).results[0]
    op.results[0].replace_all_uses_with(_padded(out, n))
    op.erase()


def _bf16_macc(op):
    """bf16.macc: Zvfbfwma's vfwmaccbf16.vv over its elements, rounding as frm says (7), tail and mask agnostic (3)."""
    import mlir.ir as ir
    n = _length(op.results[0].type)
    start, a, b = (_scalable(v) for v in op.operands)
    frm, vl, policy = (_const(_int_attr(64, k)) for k in (7, n, 3))
    got = _call("llvm.riscv.vfwmaccbf16", [start, a, b, frm, vl, policy], [start.type]).result
    padded = ir.VectorType.get([1 << (n - 1).bit_length()], ir.F32Type.get())
    out = ir.Operation.create("llvm.intr.vector.extract", results=[padded], operands=[got],
                              attributes={"pos": _int_attr(64, 0)}).result
    op.results[0].replace_all_uses_with(_padded(out, n))
    op.erase()


def _scalable(v):
    """Fixed vector `v` in the scalable register group that holds it, undefined past its end."""
    import mlir.ir as ir
    from mlir.dialects import llvm
    from ....contract import machine
    element, n = ir.VectorType(v.type).element_type, _length(v.type)
    padded = 1 << (n - 1).bit_length()
    if n < padded:
        mask = ir.DenseI32ArrayAttr.get(list(range(n)) + [-1] * (padded - n))
        v = ir.Operation.create("llvm.shufflevector", results=[ir.VectorType.get([padded], element)], operands=[v, v],
                                attributes={"mask": mask}).results[0]
    group = ir.VectorType.get([max(1, padded // (machine.VLEN_BITS // 64))], element, scalable=[True])
    return ir.Operation.create("llvm.intr.vector.insert", results=[group], operands=[llvm.PoisonOp(group).result, v],
                               attributes={"pos": _int_attr(64, 0)}).results[0]


def _padded(v, n):
    """The first n elements of fixed vector `v`, its element 0 again past its end (llvm.shufflevector); `v` itself
    when it has n."""
    import mlir.ir as ir
    vt = ir.VectorType(v.type)
    if vt.shape[0] == n:
        return v
    return ir.Operation.create(
        "llvm.shufflevector", results=[ir.VectorType.get([n], vt.element_type)], operands=[v, v],
        attributes={"mask": ir.DenseI32ArrayAttr.get([i if i < vt.shape[0] else 0 for i in range(n)])}).results[0]


def _sfu(opcode, imm):
    return lambda op: _replace(op, "vcix.v.iv", {"opcode": _int_attr(64, opcode), "imm": _int_attr(32, imm)})


def _eup_push(op):
    """EUP (the v6e's, examples/tpuv6e): sfu_push is sf.vc.vv opcode 3 reading vs2, its 11:7 immediate the
    function (EUP_FUNCTION, 2^x unsaid), vl the vector's length."""
    from .lower_math import EUP_FUNCTION
    x = op.operands[0]
    fn = _str(op.attributes[EUP_FUNCTION]) if EUP_FUNCTION in op.attributes else "exp2"
    if fn not in EUP_ENCODINGS:
        raise NotImplementedError(f"{EUP_FUNCTION} {fn!r}: the EUP computes {sorted(EUP_ENCODINGS)}: {op}")
    opcode, field, vl = _const(_int_attr(64, 3)), _const(_int_attr(64, EUP_ENCODINGS[fn])), _const(_vl_of(x.type))
    _intrinsic(op, "llvm.riscv.sf.vc.vv.se", [opcode, field, x, x, vl])


def _eup_pop(op):
    """sfu_pop is sf.vc.v.x opcode 3 writing vd."""
    ty = op.results[0].type
    opcode, none, vl = _const(_int_attr(64, 3)), _const(_int_attr(64, 0)), _const(_vl_of(ty))
    _intrinsic(op, "llvm.riscv.sf.vc.v.x.se", [opcode, none, none, vl], [ty])


def _mxu(opcode, imm):
    """MXU (examples/tpu/mxu.hpp): vmatmul, vmatpush, vmatprep are sf.vc.iv opcodes 0, 1, 2; each immediate is
    the operand format with the instruction's own bits beside it, rd array 0 and E5M2_RD for an E5M2."""
    return lambda op: _replace(op, "vcix.iv", {"opcode": _int_attr(64, opcode), "imm": _int_attr(64, imm(op)),
                                               "rd": _int_attr(64, (_int(op.attributes["format"]) & E5M2_RD)
                                                               | _array(op))})


def _mxu_prep_msk(op):
    """The masked vmatprep is sf.vc.xv of PREP_MSK_OPCODE's opcode for its format, rd the array (E5M2_RD for an
    E5M2), the words in vs2 and the rows live in rs1."""
    import mlir.ir as ir
    from mlir.dialects import arith
    words, vl, live = op.operands
    fmt = _int(op.attributes["format"])
    i32 = ir.IntegerType.get_signless(32)
    rs1 = arith.TruncIOp(i32, live).result
    _intrinsic(op, "llvm.riscv.sf.vc.xv.se", [_const(_int_attr(64, PREP_MSK_OPCODE[fmt & FORMAT_BITS])),
                                             _const(_int_attr(64, (fmt & E5M2_RD) | _array(op))), words, rs1, vl])


def _mxu_pop(op):
    """vpop is sf.vc.v.i opcode 2, the upper columns' with SECOND, its format (0 singles, 1 int32) beside it, ADD
    with the next array's rows added (vpop.add), the array in rs2."""
    imm = (_int(op.attributes["format"]) & FORMAT_BITS) | (SECOND if _bool(op.attributes["upper"]) else 0)
    if "add" in op.attributes:
        imm |= ADD
    _replace(op, "vcix.v.i", {"opcode": _int_attr(64, 2), "imm": _int_attr(64, imm), "rs2": _int_attr(64, _array(op))})


def _array(op):
    """The array a unit op is for: its `array`, else 0 (rd[3:0] of sf.vc.iv, rs2 of sf.vc.v.i)."""
    return _int(op.attributes["array"]) if "array" in op.attributes else 0


def _xlu_push(op):
    """XLU (examples/tpu/xlu.hpp): xlu_push is sf.vc.iv opcode 3, carrying the pass's (pre, XU, post) bits, its rd
    the unit and LAST where the push closes its tile."""
    imm = _xlu_mode_imm(_str(op.attributes["mode"]))
    _replace(op, "vcix.iv", {"opcode": _int_attr(64, 3), "imm": _int_attr(64, imm),
                             "rd": _int_attr(64, _unit(op) | (LAST if "last" in op.attributes else 0))})


def _xlu_pop(op):
    """xlu_pop is sf.vc.v.i opcode 1, with the push's bits, its unit in rs2."""
    imm = _xlu_mode_imm(_str(op.attributes["mode"]))
    _replace(op, "vcix.v.i", {"opcode": _int_attr(64, 1), "imm": _int_attr(64, imm), "rs2": _int_attr(64, _unit(op))})


def _xlu_set_pattern(op):
    """xlu_set_pattern is sf.vc.ivv opcode 3."""
    lanes, vl = op.operands
    opcode, none = _const(_int_attr(64, 3)), _const(_int_attr(64, 0))
    _intrinsic(op, "llvm.riscv.sf.vc.ivv.se", [opcode, lanes, lanes, none, vl])


def _unit(op):
    """The XLU a cross-lane op is for: its `unit`, else 0."""
    return _int(op.attributes["unit"]) if "unit" in op.attributes else 0


def _xlu_push_reduce(op):
    """xlu_push_reduce is sf.vc.ivv opcode 2, its immediate the reduce kind, the unit at [3] and LAST where
    the push closes its tile."""
    import mlir.ir as ir
    w, vl = op.operands
    vt = ir.VectorType(w.type)
    opcode = _const(_int_attr(64, 2))
    zero = _const(ir.DenseElementsAttr.get_splat(vt, ir.IntegerAttr.get(vt.element_type, 0)), w.type)
    last = LAST if "last" in op.attributes else 0
    field = XLU_REDUCE_FIELD[_str(op.attributes["kind"])] | _unit(op) << 3 | last
    kind = _const(_int_attr(64, _simm5(field)))
    _intrinsic(op, "llvm.riscv.sf.vc.ivv.se", [opcode, zero, w, kind, vl])


def _prep_imm(op):
    return (_int(op.attributes["format"]) & FORMAT_BITS) | (SECOND if _bool(op.attributes["input"]) else 0)


def _push_imm(op):
    half = SECOND_HALF if _bool(op.attributes["second_half"]) else FIRST_HALF
    xpose = XPOSE if op.name == MXU_PUSH_XPOSE else 0
    return _simm5((_int(op.attributes["format"]) & FORMAT_BITS) | half | xpose)


def _matmul_imm(op):
    return (_int(op.attributes["format"]) & FORMAT_BITS) | (LATCH if _bool(op.attributes["latch"]) else 0)


#: unit op name -> its encoder, which replaces the op where it stands.
TO_VCIX = {
    "pytorchsim_tpu.bf16.macc": _bf16_macc,
    **{MISC_OP + name: _misc(name) for name in MISC_ENCODINGS if name != "unpack_b11"},
    MISC_OP + "unpack_b11": _unpack_b11,
    "pytorchsim_tpu.fp8.convert": _fp8_convert,
    **{f"pytorchsim_tpu.sfu.{fn}": _sfu(*code) for fn, code in SFU_ENCODINGS.items()},
    "pytorchsim_tpu.eup.push": _eup_push,
    "pytorchsim_tpu.eup.pop": _eup_pop,
    MXU_PREP: _mxu(INSTRUCTIONS[MXU_PREP][1], _prep_imm),
    MXU_PUSH: _mxu(INSTRUCTIONS[MXU_PUSH][1], _push_imm),
    MXU_PUSH_XPOSE: _mxu(INSTRUCTIONS[MXU_PUSH_XPOSE][1], _push_imm),
    "pytorchsim_tpu.mxu.prep.msk": _mxu_prep_msk,
    MXU_MATMUL: _mxu(INSTRUCTIONS[MXU_MATMUL][1], _matmul_imm),
    "pytorchsim_tpu.mxu.pop": _mxu_pop,
    "pytorchsim_tpu.xlu.push": _xlu_push,
    "pytorchsim_tpu.xlu.pop": _xlu_pop,
    "pytorchsim_tpu.xlu.set_pattern": _xlu_set_pattern,
    "pytorchsim_tpu.xlu.push_reduce": _xlu_push_reduce,
}

FORBIDS = tuple(TO_VCIX)
MARKERS = FORBIDS


def run(module, **_):
    """Every unit op replaced where it stands by its encoder's instruction."""
    from mlir.ir import InsertionPoint
    for op in [o for o in walk(module.operation) if o.name in TO_VCIX]:
        with InsertionPoint(op), op.location:
            TO_VCIX[op.name](op)
    return module
