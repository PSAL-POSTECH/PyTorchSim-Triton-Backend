"""tpu-lower-step: vector.step as the core's vid.v (llvm.riscv.vid), at the width its index casts all take."""
import mlir.ir as ir

MARKERS = ("vector.step",)


def build_step(n, ity, vlen):
    """0, 1, ... `n` - 1 of the integer type `ity`: vid.v over the next power of two, cut to `n`."""
    from mlir.dialects import arith, llvm
    i64, width, whole = ir.IntegerType.get_signless(64), ir.IntegerType(ity).width, 1 << (n - 1).bit_length()
    sc = ir.VectorType.get([max(1, -(-whole * width // vlen)) * 64 // width], ity, scalable=[True])
    got = llvm.call_intrinsic(sc, "llvm.riscv.vid", [llvm.PoisonOp(sc).result, arith.ConstantOp(i64, n).result], [], [])
    for length in dict.fromkeys((whole, n)):
        got = ir.Operation.create("llvm.intr.vector.extract", results=[ir.VectorType.get([length], ity)],
                                  operands=[got], attributes={"pos": ir.IntegerAttr.get(i64, 0)}).results[0]
    return got


def run(module, *, subtarget, **_):
    """Each vector.step as vid.v, not a dense constant: a step turned non-affine would be read from a constant pool
    in DRAM, which no vector load of this machine reaches. vid.v is at the width its index casts all take. A
    length that is no power of two is the first elements of the next one's. One wider than a register group at the
    ISA's widest LMUL, subtarget.max_lmul, is left, which LLVM splits or builds itself."""
    from mlir.dialects import arith
    from ....support.ir_utils import walk
    vlen = subtarget.vlen_bits
    i64 = ir.IntegerType.get_signless(64)
    for op in [o for o in walk(module.operation) if o.name == "vector.step"]:
        vt = ir.VectorType(op.results[0].type)
        n = vt.shape[0]
        whole = 1 << (n - 1).bit_length()
        casts = [u.owner for u in op.results[0].uses]
        kinds = {str(ir.VectorType(c.results[0].type).element_type) for c in casts
                 if c.name in ("arith.index_cast", "arith.index_castui")}
        narrow = len(kinds) == 1 and len(casts) == sum(
            c.name in ("arith.index_cast", "arith.index_castui") for c in casts)
        ity = ir.VectorType(casts[0].results[0].type).element_type if narrow else (
            vt.element_type if isinstance(vt.element_type, ir.IntegerType) else i64)
        width = ir.IntegerType(ity).width
        if whole * width > vlen * subtarget.max_lmul:
            continue
        with ir.InsertionPoint(op), op.location:
            got = build_step(n, ity, vlen)
            if narrow:
                for c in casts:
                    c.results[0].replace_all_uses_with(got)
                    c.erase()
            else:
                if got.type != vt:
                    got = arith.IndexCastOp(vt, got).result
                op.results[0].replace_all_uses_with(got)
        op.erase()
