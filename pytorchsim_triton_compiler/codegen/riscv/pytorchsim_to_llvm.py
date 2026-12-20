"""convert-pytorchsim-to-llvm, RISC-V: a lane value's broadcast and row reduction lowered to RVV (vrgather,
vfred*/vred*), vector.step as vid.v, short loops promoted at the ISA's LMUL, then the scratchpad reserved in
.spad. The machine-neutral steps are passes/conversion/pytorchsim_to_llvm.py's. The riscv codegen's TO_LLVM is the order."""

import os

from ...passes.conversion.pytorchsim_to_llvm import (
    STANDARD_PIPELINE, STANDARD_STEPS, _remove_asserts, forward_spad_values, lower_strided_accesses)

SCRATCHPAD_SECTION = ".spad"
SCRATCHPAD_TOP_SECTION = ".spadtop"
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
    from ...passes.utils.bank_layout import lanes_of_shape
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


def reserve_scratchpad_storage(module, vectorlane, vlen_bits, poison=0):
    """Every scratchpad global as a dso_local DEFINITION of ONE lane's share in `.spad` (llc reaches
    it PC-relatively), starting on a vector-register boundary (a whole-register load never straddles
    two), plus the bank-top anchor; every slot `poison` in each byte when it is not 0."""
    from mlir.dialects.llvm import ArrayType
    from mlir.ir import IntegerAttr, IntegerType, StringAttr, TypeAttr, UnitAttr
    from ...passes.utils.bank_layout import SPAD_SPACE, need_per_lane
    top = module.operation.regions[0].blocks[0]
    reserved = []
    for op in [o.operation for o in top.operations
               if o.operation.name == "llvm.mlir.global"
               and IntegerAttr(o.operation.attributes["addr_space"]).value == SPAD_SPACE]:
        name = StringAttr(op.attributes["sym_name"]).value
        numel, elem, lanes = _flatten(TypeAttr(op.attributes["global_type"]).value)
        count = need_per_lane(numel, lanes, vectorlane)
        value = _poison_tile(count, elem, poison) if poison else _zero_tile(count, elem)
        op.attributes["global_type"] = TypeAttr.get(ArrayType.get(elem, count))
        op.attributes["value"] = value
        op.attributes["section"] = StringAttr.get(SCRATCHPAD_SECTION)
        op.attributes["dso_local"] = UnitAttr.get()
        op.attributes["alignment"] = IntegerAttr.get(IntegerType.get_signless(64), vlen_bits // 8)
        reserved.append((name, count, elem))
    if reserved:
        anchor = _mint_the_bank_top_anchor(top)
        if poison:
            _mint_the_poisoned_size(top, reserved, vlen_bits // 8, anchor, poison)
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
    from ...passes.utils.ir_utils import _i64_signed, elem_bytes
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
    from ...passes.utils.ir_utils import module_facts
    return SCRATCHPAD_POISON_BYTES_SYMBOL in module_facts(lowered)[1]


def promote_short_loops(module, subtarget):
    """Every loop of constant bounds that runs once, or whose trips each step at least one register
    of its widest element and together no more than one register group at subtarget.max_lmul (a
    one-trip loop the spill retry narrowed), becomes its body once per trip in place: the stores
    one op leaves and the loads of the next meet in one block, and each trip's values stay registers."""
    from mlir.dialects import arith
    from mlir.ir import IndexType, InsertionPoint, IntegerAttr
    from ...passes.utils.ir_utils import clone_ops, const_index, loop_bounds, trip_count, walk
    vlen = subtarget.vlen_bits
    for loop in reversed([o for o in walk(module.operation)
                          if o.name in ("scf.for", "affine.for") and trip_count(o)]):
        trips = trip_count(loop)
        first, _, step = loop_bounds(loop)
        widest = _widest_bits(loop, step) if trips != 1 else 0
        if trips != 1 and not vlen <= step * widest <= trips * step * widest <= vlen * subtarget.max_lmul:
            continue
        body = loop.regions[0].blocks[0]
        ops = [o.operation for o in body.operations]
        iv, carried = body.arguments[0], list(loop.operands)[len(loop.operands) - len(loop.results):]
        for k in range(trips):
            with InsertionPoint(loop), loop.location:
                at = first + k * step
                mapping = {iv: const_index(at) if isinstance(iv.type, IndexType)
                           else arith.ConstantOp(iv.type, IntegerAttr.get(iv.type, at)).result}
            mapping.update(zip(list(body.arguments)[1:], carried))
            clone_ops(ops[:-1], mapping, InsertionPoint(loop))
            carried = [mapping.get(v, v) for v in ops[-1].operands]
        for r, v in zip(loop.results, carried):
            r.replace_all_uses_with(v)
        loop.erase()


def _widest_bits(loop, step):
    """The widest element of the vectors of `step` elements a trip of `loop` makes or reads; 0 for a
    loop that steps no such vector, which only one trip promotes."""
    from mlir.ir import VectorType
    from ...passes.utils.ir_utils import elem_bits
    widest = 0
    for o in loop.regions[0].blocks[0].operations:
        for v in list(o.results) + list(o.operands):
            try:
                vt = VectorType(v.type)
            except (TypeError, ValueError):
                continue
            if vt.shape == [step]:
                widest = max(widest, elem_bits(vt.element_type))
    return widest


def lower_steps(module, subtarget):
    """vector.step as the core's vid.v: lowered to a dense constant, a step that a promoted loop's
    constant offsets or an xor turn into a non-affine one would be read from a constant pool in DRAM,
    which no vector load of this machine reaches. vid.v is at the width its index casts all take. A
    length no register group holds whole (not a power of two, or wider than one group at the ISA's
    widest LMUL, subtarget.max_lmul) is left a constant, which LLVM splits or builds itself."""
    import mlir.ir as ir
    from mlir.dialects import arith, llvm
    from ...passes.utils.ir_utils import walk
    vlen = subtarget.vlen_bits
    i64 = ir.IntegerType.get_signless(64)
    for op in [o for o in walk(module.operation) if o.name == "vector.step"]:
        vt = ir.VectorType(op.results[0].type)
        n = vt.shape[0]
        if n & (n - 1):
            continue
        casts = [u.owner for u in op.results[0].uses]
        kinds = {str(ir.VectorType(c.results[0].type).element_type) for c in casts
                 if c.name in ("arith.index_cast", "arith.index_castui")}
        narrow = len(kinds) == 1 and len(casts) == sum(
            c.name in ("arith.index_cast", "arith.index_castui") for c in casts)
        ity = ir.VectorType(casts[0].results[0].type).element_type if narrow else (
            vt.element_type if isinstance(vt.element_type, ir.IntegerType) else i64)
        width = ir.IntegerType(ity).width
        if n * width > vlen * subtarget.max_lmul:
            continue
        groups = max(1, -(-n * width // vlen))
        with ir.InsertionPoint(op), op.location:
            sc = ir.VectorType.get([groups * 64 // width], ity, scalable=[True])
            got = llvm.call_intrinsic(sc, "llvm.riscv.vid",
                                      [llvm.PoisonOp(sc).result, arith.ConstantOp(i64, n).result], [], [])
            got = ir.Operation.create("llvm.intr.vector.extract", results=[ir.VectorType.get([n], ity)],
                                      operands=[got],
                                      attributes={"pos": ir.IntegerAttr.get(i64, 0)}).results[0]
            if narrow:
                for c in casts:
                    c.results[0].replace_all_uses_with(got)
                    c.erase()
            else:
                if got.type != vt:
                    got = arith.IndexCastOp(vt, got).result
                op.results[0].replace_all_uses_with(got)
        op.erase()



LANE_BENEFIT = 2
"""Above the benefit upstream's vector-to-LLVM patterns take (1): a lane value's op is these patterns'."""


# A lane value's broadcast: vrgather of element 0 over the register group of the next power of two.

def is_lane_broadcast(op):
    """A vector.broadcast whose source is a vector of one element."""
    from mlir.dialects import vector
    from mlir.ir import VectorType
    if not isinstance(op.opview, vector.BroadcastOp) or not isinstance(op.operands[0].type, VectorType):
        return False
    src = VectorType(op.operands[0].type)
    return all(d == 1 for d in src.shape)


def _gather0(src, n, elem, vlen):
    """`src`'s element 0 in all `n` positions: a vrgather over the register group of next_pow2(n),
    extracted at that power of two, then narrowed to `n`."""
    from ...passes.utils.register_groups import integer_view, register_group
    from mlir.dialects import arith, llvm
    from mlir.ir import IntegerAttr, IntegerType, Operation, VectorType
    ity, there, back = integer_view(elem)
    whole, m = register_group(n, ity.width, vlen)
    i64 = IntegerType.get_signless(64)
    one = there(VectorType.get([1], ity), src).result if there else src
    sc = VectorType.get([m * 64 // ity.width], ity, scalable=[True])
    poison = llvm.PoisonOp(sc).result
    put = Operation.create("llvm.intr.vector.insert", results=[sc], operands=[poison, one],
                           attributes={"pos": IntegerAttr.get(i64, 0)}).results[0]
    wide = llvm.call_intrinsic(sc, "llvm.riscv.vrgather.vx",
                               [poison, put, arith.ConstantOp(i64, 0).result,
                                arith.ConstantOp(i64, n).result], [], [])
    for k in dict.fromkeys([whole, n]):
        wide = Operation.create("llvm.intr.vector.extract", results=[VectorType.get([k], ity)],
                                operands=[wide],
                                attributes={"pos": IntegerAttr.get(i64, 0)}).results[0]
    return back(VectorType.get([n], elem), wide).result if back else wide


def _lower_broadcast(op, rewriter, vlen):
    """The pattern on a lane broadcast `op`: erased unused, refused to rank above 1, else its
    source (one element) or its gather; True, no match, for any other broadcast."""
    from ...passes.utils.register_groups import LaneBroadcastRefused
    from mlir.ir import VectorType
    op = op.operation
    if not is_lane_broadcast(op):
        return True
    res = VectorType(op.results[0].type)
    if not any(True for _ in op.results[0].uses):
        rewriter.erase_op(op)
        return False
    if len(res.shape) != 1:
        raise LaneBroadcastRefused(f"a lane value broadcast to rank {len(res.shape)}: {op}")
    if res.shape[0] == 1:
        wide = op.operands[0]
    else:
        with rewriter.ip, op.location:
            wide = _gather0(op.operands[0], res.shape[0], res.element_type, vlen)
    rewriter.replace_op(op, [wide])
    return False


# A lane's row reduction: one vfred*/vred* over the group holding the row, the answer read at element 0.

_FLOAT_REDUCE = {"add": "vfredusum", "maxnumf": "vfredmax", "minnumf": "vfredmin"}

_INT_REDUCE = {"add": "vredsum", "maxsi": "vredmax", "minsi": "vredmin", "maxui": "vredmaxu",
              "minui": "vredminu", "and": "vredand", "or": "vredor", "xor": "vredxor"}

_FRM_DYNAMIC = 7


def _kind(op):
    from ...passes.utils.ir_utils import enum_of
    return enum_of(op.attributes["kind"], "#vector.kind<%s>",
                   sorted(set(_FLOAT_REDUCE) | set(_INT_REDUCE) | {"mul", "maximumf", "minimumf"}))


def lane_reduction_instruction(kind, elem):
    """The RVV reduction that folds `kind` over `elem`, or None when the V extension has none."""
    from mlir.ir import F32Type, F64Type, IntegerType
    if isinstance(elem, (F32Type, F64Type)):
        return _FLOAT_REDUCE.get(kind)
    if isinstance(elem, IntegerType) and elem.width in (8, 16, 32, 64):
        return _INT_REDUCE.get(kind)
    return None


def is_lane_reduction(op):
    """A vector.multi_reduction of vector<1xN> over dim 1 into vector<1>."""
    from mlir.dialects import vector
    from mlir.ir import VectorType
    if not isinstance(op.opview, vector.MultiDimReductionOp) \
            or not isinstance(op.results[0].type, VectorType):
        return False
    src, res = VectorType(op.operands[0].type), VectorType(op.results[0].type)
    return list(src.shape)[:1] == [1] and len(src.shape) == 2 and list(res.shape) == [1]


def _scalable(n_regs, elem):
    from mlir.ir import VectorType
    return VectorType.get([n_regs * 64 // elem.width], elem, scalable=[True])


def _build_reduction(op, vlen):
    """`op` as its RVV reduction over the first n elements of the register group holding its row,
    padded to the next power of two; the answer read back from element 0."""
    from ...passes.utils.register_groups import GROUPS, LaneReductionRefused
    from mlir.dialects import arith, llvm
    from mlir.ir import DenseI64ArrayAttr, IntegerAttr, IntegerType, Operation, VectorType
    src_t = VectorType(op.operands[0].type)
    n, elem = src_t.shape[1], src_t.element_type
    kind = _kind(op)
    insn = lane_reduction_instruction(kind, elem)
    if insn is None:
        raise LaneReductionRefused(f"no RVV reduction folds <{kind}> over {elem}: {op}")
    whole = 1 << (n - 1).bit_length()
    m = next((m for m in GROUPS if whole * elem.width <= m * vlen), None)
    if m is None:
        raise LaneReductionRefused(f"a lane reduction over {n} x {elem} is wider than one "
                                   f"LMUL-{GROUPS[-1]} group at VLEN {vlen}: {op}")
    i64 = IntegerType.get_signless(64)
    flat = Operation.create("vector.shape_cast", results=[VectorType.get([n], elem)],
                            operands=[op.operands[0]]).results[0]
    if whole != n:
        flat = Operation.create("vector.shuffle", results=[VectorType.get([whole], elem)],
                                operands=[flat, flat],
                                attributes={"mask": DenseI64ArrayAttr.get(
                                    list(range(n)) + [-1] * (whole - n))}).results[0]
    group, one = _scalable(m, elem), _scalable(1, elem)
    src = Operation.create("llvm.intr.vector.insert", results=[group],
                           operands=[llvm.PoisonOp(group).result, flat],
                           attributes={"pos": IntegerAttr.get(i64, 0)}).results[0]
    acc = Operation.create("llvm.intr.vector.insert", results=[one],
                           operands=[llvm.PoisonOp(one).result, op.operands[1]],
                           attributes={"pos": IntegerAttr.get(i64, 0)}).results[0]
    tail = [arith.ConstantOp(i64, n).result]
    if insn == "vfredusum":
        tail = [arith.ConstantOp(i64, _FRM_DYNAMIC).result] + tail
    got = llvm.call_intrinsic(one, f"llvm.riscv.{insn}",
                              [llvm.PoisonOp(one).result, src, acc] + tail, [], [])
    return Operation.create("llvm.intr.vector.extract", results=[op.results[0].type],
                            operands=[got], attributes={"pos": IntegerAttr.get(i64, 0)}).results[0]


def _lower_reduction(op, rewriter, vlen):
    """The pattern on a lane reduction `op`: its RVV reduction; True, no match, for any other."""
    op = op.operation
    if not is_lane_reduction(op):
        return True
    with rewriter.ip, op.location:
        got = _build_reduction(op, vlen)
    rewriter.replace_op(op, [got])
    return False


def _lane_patterns(patterns, subtarget):
    """Add both patterns to the RewritePatternSet `patterns`, for `subtarget`'s VLEN, at LANE_BENEFIT."""
    from mlir.dialects import vector
    vlen = subtarget.vlen_bits
    patterns.add(vector.BroadcastOp, lambda op, rw: _lower_broadcast(op, rw, vlen), benefit=LANE_BENEFIT)
    patterns.add(vector.MultiDimReductionOp, lambda op, rw: _lower_reduction(op, rw, vlen),
                 benefit=LANE_BENEFIT)


def _refuse_lane_values_left(module):
    """Refuse `module` if a lane value's broadcast or row reduction is left in it."""
    from ...passes.utils.ir_utils import walk
    from ...passes.utils.register_groups import LaneBroadcastRefused, LaneReductionRefused
    ops = walk(module.operation)
    left = [o for o in ops if is_lane_broadcast(o)]
    if left:
        raise LaneBroadcastRefused(f"the lane patterns left a lane value's broadcast: {left[0]}")
    left = [o for o in ops if is_lane_reduction(o)]
    if left:
        raise LaneReductionRefused(f"the lane patterns left a lane reduction: {left[0]}")


def lower_lane_values(module, subtarget):
    """A lane value's broadcast and row reduction lowered by the patterns above, in a walk that neither
    folds nor erases anything else, then refused if one is left; upstream's vector-to-LLVM patterns
    cannot join that set from the bindings, so these run first and the standard steps never see them."""
    from mlir.rewrite import RewritePatternSet, walk_and_apply_patterns
    patterns = RewritePatternSet()
    _lane_patterns(patterns, subtarget)
    walk_and_apply_patterns(module.operation, patterns.freeze())
    _refuse_lane_values_left(module)


LOOPS_PROMOTED = "pytorchsim.loops_promoted"
"""The module attribute run() sets when it promotes the one-trip loops: the retry's widths stood."""

def run(module, *, vectorlane, subtarget, dump=None, timing=False, promote=True, lap=None, **_):
    """Lower `module` to the LLVM dialect in place and return the scratchpad reservations;
    `dump(name, module)`, when given, runs after each standard step. SCRATCHPAD_POISON_ENV is read here
    alone, and never for the timed binary (timing=True), whose data no one reads."""
    from mlir.ir import UnitAttr
    from mlir.passmanager import PassManager
    from ...passes.utils.bank_layout import lower_bank_views, lower_retyped_views
    from ...passes.utils.liveness import lower_program_ids
    from ...passes.conversion import fp8_to_zvfp8
    ctx = module.context
    if timing:
        _remove_asserts(module)
    lower_program_ids(module)
    lower_lane_values(module, subtarget)
    lower_bank_views(module)
    lower_retyped_views(module)
    lower_strided_accesses(module)
    lower_steps(module, subtarget)
    fp8_to_zvfp8.run(module, subtarget=subtarget)
    if promote:
        promote_short_loops(module, subtarget)
        forward_spad_values(module)
        module.operation.attributes[LOOPS_PROMOTED] = UnitAttr.get(ctx)
    if lap is not None:
        from ...passes import pass_name
        lap(f"{pass_name(__name__)}: its own steps")
    if dump is None:
        PassManager.parse(STANDARD_PIPELINE, ctx).run(module.operation)
    else:
        for step in STANDARD_STEPS:
            PassManager.parse(f"builtin.module({step})", ctx).run(module.operation)
            dump(step.split("{")[0].split("(")[-1].rstrip(")"), module)
    reserved = reserve_scratchpad_storage(module, vectorlane, subtarget.vlen_bits,
                                    0 if timing else scratchpad_poison())
    place_kernel_code(module)
    if dump is not None:
        dump("pytorchsim-reserve-scratchpad-storage", module)
    return reserved
