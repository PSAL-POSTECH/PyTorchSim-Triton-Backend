"""tpu-lower-lane-broadcast: the broadcast of a lane value (a vector of one element) as a vrgather of its element 0
over the register group of the next power of two; refused when it has no such lowering."""

MARKERS = ("vector.broadcast",)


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


def _refuse_lane_values_left(module):
    """Refuse `module` if a lane value's broadcast is left in it."""
    from ...passes.utils.ir_utils import walk
    from ...passes.utils.register_groups import LaneBroadcastRefused
    left = [o for o in walk(module.operation) if is_lane_broadcast(o)]
    if left:
        raise LaneBroadcastRefused(f"the lane patterns left a lane value's broadcast: {left[0]}")


def run(module, *, subtarget, **_):
    """Each lane value's broadcast lowered by the pattern above, in a walk that neither folds nor erases anything
    else, then refused if one is left."""
    from mlir.dialects import vector
    from mlir.rewrite import RewritePatternSet, walk_and_apply_patterns
    vlen = subtarget.vlen_bits
    patterns = RewritePatternSet()
    patterns.add(vector.BroadcastOp, lambda op, rw: _lower_broadcast(op, rw, vlen))
    walk_and_apply_patterns(module.operation, patterns.freeze())
    _refuse_lane_values_left(module)
