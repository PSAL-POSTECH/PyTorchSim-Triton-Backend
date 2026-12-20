"""tpu-lower-step: vector.step as the core's vid.v (llvm.riscv.vid), at the width its index casts all take."""
MARKERS = ("vector.step",)


def run(module, *, subtarget, **_):
    """Each vector.step as vid.v, not a dense constant: a step turned non-affine would be read from a constant pool
    in DRAM, which no vector load of this machine reaches. vid.v is at the width its index casts all take. A
    length no register group holds whole (not a power of two, or wider than one group at the ISA's widest LMUL,
    subtarget.max_lmul) is left, which LLVM splits or builds itself."""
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
