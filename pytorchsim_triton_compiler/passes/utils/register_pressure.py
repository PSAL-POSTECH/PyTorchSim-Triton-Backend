"""register_pressure: the vector registers a run of ops keeps live at once (registers_live)."""


def registers_live(ops, carried, words, vlen, free=lambda v: False):
    """The vector registers `ops` (in order) keep live at once, each vector value `words` of its own
    element wide (an index 64 bits, a mask a register): the most their results hold together, the
    vectors they take from outside, and the `carried` ones a loop around them carries. A value `free`
    says holds none (a splat constant, which goes to an instruction as a scalar) counts none."""
    from mlir.ir import BlockArgument, IndexType, VectorType
    from .ir_utils import elem_bits

    def regs(v):
        if not isinstance(v.type, VectorType) or VectorType(v.type).shape == [1] or free(v):
            return 0
        e = VectorType(v.type).element_type
        bits = 64 if isinstance(e, IndexType) else elem_bits(e)
        return -(-words * bits // vlen)
    made = {r for o in ops for r in o.results}
    last = {}
    for i, o in enumerate(ops):
        for v in o.operands:
            last[v] = i
    outside = {v for o in ops for v in o.operands
               if v not in made and not isinstance(v, BlockArgument) and isinstance(v.type, VectorType)}
    peak = 0
    for i in range(len(ops)):
        peak = max(peak, sum(regs(r) for o in ops[:i + 1] for r in o.results if last.get(r, -1) >= i))
    return peak + sum(regs(v) for v in outside) + sum(regs(a) for a in carried)
