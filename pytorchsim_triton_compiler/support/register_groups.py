"""register_groups: the register groups a lane's own row is held in on RVV -- the LMULs a group takes
(GROUPS), the group a row of n elements fits (register_group), the integer element a value is moved as
(integer_view), and the registers a run of ops keeps live at once (registers_live); a row no group holds
is refused (LaneBroadcastRefused, LaneReductionRefused)."""

GROUPS = (1, 2, 4, 8)


class LaneBroadcastRefused(Exception):
    """A lane value's broadcast no register group takes: refused, never scalarized."""


class LaneReductionRefused(Exception):
    """A lane reduction no RVV instruction or register group takes: refused, never scalarized."""


def integer_view(elem):
    """(the integer element a lane value of `elem` is gathered as, the cast there, the cast back)."""
    from mlir.dialects import arith
    from mlir.ir import BF16Type, F16Type, F32Type, F64Type, IndexType, IntegerType
    if isinstance(elem, IndexType):
        return IntegerType.get_signless(64), arith.IndexCastOp, arith.IndexCastOp
    if isinstance(elem, IntegerType) and elem.width == 1:
        return IntegerType.get_signless(8), arith.ExtUIOp, arith.TruncIOp
    if isinstance(elem, IntegerType) and elem.width in (8, 16, 32, 64):
        return elem, None, None
    if isinstance(elem, (BF16Type, F16Type, F32Type, F64Type)):
        return IntegerType.get_signless(elem.width), arith.BitcastOp, arith.BitcastOp
    raise LaneBroadcastRefused(f"a lane value of element type {elem} has no integer view to gather")


def register_group(n, bits, vlen):
    """(next_pow2(n), the LMUL of the group that holds that many `bits`-bit elements at `vlen`)."""
    whole = 1 << (n - 1).bit_length()
    m = next((m for m in GROUPS if whole * bits <= m * vlen), None)
    if m is None:
        raise LaneBroadcastRefused(
            f"a lane value broadcast to {n} x i{bits} needs {whole * bits // vlen} registers at "
            f"VLEN {vlen}, above one LMUL-{GROUPS[-1]} group")
    return whole, m


def registers_live(ops, carried, words, vlen, free=lambda v: False):
    """The vector registers `ops` (in order) keep live at once, each vector value `words` of its own
    element wide (an index 64 bits, a mask a register): the most their results hold together, the
    vectors they take from outside, and the `carried` ones a loop around them carries. A loop among them
    holds what its body does and what it carries, which its results are; a bitcast is the value it casts. A value
    `free` says holds none (a splat constant, which goes to an instruction as a scalar) counts none. A runtime
    attribute record and the ops made for it alone are no code of the timed binary, so they count none."""
    from mlir.ir import BlockArgument, IndexType, VectorType
    from ..pipeline.target_independent.mark_runtime_attributes import PLUMBING, RECORDS
    from .ir_utils import elem_bits

    def regs(v):
        if not isinstance(v.type, VectorType) or VectorType(v.type).shape == [1] or free(v):
            return 0
        e = VectorType(v.type).element_type
        bits = 64 if isinstance(e, IndexType) else elem_bits(e)
        return -(-words * bits // vlen)

    def code(run):
        return [o for o in run if o.name not in RECORDS and PLUMBING not in o.attributes]

    def bodies(o):
        return [(list(b.arguments), code(x.operation for x in b.operations)) for r in o.regions for b in r.blocks]

    def cast_from(v):
        while not isinstance(v, BlockArgument) and v.owner.name == "arith.bitcast":
            v = v.owner.operands[0]
        return v

    def reads(o):
        return [cast_from(v) for v in o.operands] + [v for _, body in bodies(o) for x in body for v in reads(x)]

    def made(run):
        return {v for o in run for v in o.results} | {
            v for o in run for args, body in bodies(o) for v in [*args, *made(body)]}

    def most(run):
        last = {v: i for i, o in enumerate(run) for v in reads(o)}
        peak = 0
        for i, o in enumerate(run):
            held = sum(regs(r) for x in run[:i] if x.name != "arith.bitcast" for r in x.results if last.get(r, -1) >= i)
            own = sum(regs(r) for r in o.results if r in last and o.name != "arith.bitcast")
            peak = max(peak, held + max([own] + [sum(map(regs, args)) + most(body) for args, body in bodies(o)]))
        return peak
    ops = code(ops)
    inside = made(ops)
    outside = {v for o in ops for v in reads(o) if v not in inside and not isinstance(v, BlockArgument)}
    return most(ops) + sum(map(regs, outside)) + sum(map(regs, carried))
