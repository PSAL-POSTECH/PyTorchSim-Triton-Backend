"""spread_masks: a condition that several vectors are cleared by is spread over a register, all ones where it holds, and
each of them is one `and` with it. The core reads a mask from register 0 alone: one read again is copied there every
time, and what is computed under it starts from a copy of the zeros it leaves."""


def spread_masks(s, module):
    """How many selects of `module` against zero became an `and`."""
    functions = [o for o in s.u.walk(module.operation) if o.name == "func.func"]
    return sum(_spread(s, block) for f in functions for block in f.regions[0].blocks)


def _spread(s, block):
    from mlir.dialects import arith, vector
    ir, readers, of, table, done = s.ir, {}, {}, {}, 0
    for op in [o.operation for o in block.operations]:
        if op.name == "arith.select" and _fits(s, op.results[0].type) and _is_zero(ir, op.operands[2]):
            readers.setdefault(_number(s, op.operands[0], of, table), []).append(op)
    for selects in readers.values():
        if not isinstance(selects[0].operands[0].type, ir.VectorType) or len(selects) < 2:
            continue
        for op in selects:              # each its own, which llc makes one: the block is placed value by value
            mask, x, _ = op.operands
            shape, width = ir.VectorType(x.type).shape, _width(s, x.type)
            ones = ir.VectorType.get(shape, ir.IntegerType.get_signless(width))
            # an `and` is the same at any element width: at 32 bits it is in the units' own vector configuration
            words = ir.VectorType.get([shape[0] * width // 32], ir.IntegerType.get_signless(32))
            with ir.InsertionPoint(op), op.location:
                spread = vector.BitCastOp(words, arith.ExtSIOp(ones, mask).result).result
                kept = arith.AndIOp(vector.BitCastOp(words, x).result, spread).result
                op.results[0].replace_all_uses_with(vector.BitCastOp(x.type, kept).result)
            op.erase()
        done += len(selects)
    return done


def _number(s, v, of, table):
    """The number of the value `v` in `of`: that of every value computed alike of the same values."""
    from .....support.ir_utils import attrs_of, producer
    if v not in of:
        made, alike = producer(v), v
        if made is not None and not len(made.regions) and len(made.results) == 1 and s.effects.touches(made).nothing:
            alike = (made.name, str(v.type), tuple(sorted((k, str(a)) for k, a in attrs_of(made).items())),
                     tuple(_number(s, x, of, table) for x in made.operands))
        of[v] = table.setdefault(alike, len(table))
    return of[v]


def _width(s, t):
    return s.u.elem_bytes(s.ir.VectorType(t).element_type) * 8


def _fits(s, t):
    """Whether `t` is a vector of whole 32-bit words, of no more than one register."""
    from .....support.ir_utils import elem_bits
    if (not isinstance(t, s.ir.VectorType) or s.ir.VectorType(t).scalable
            or elem_bits(s.ir.VectorType(t).element_type) < 8):
        return False
    bits = s.ir.VectorType(t).shape[0] * _width(s, t)
    return bits <= s.vlen and bits % 32 == 0


def _is_zero(ir, v):
    """Whether every bit of the constant `v` is 0."""
    from .....support.ir_utils import name_of, producer
    made = producer(v)
    if name_of(made) == "vector.broadcast":
        made = producer(made.operands[0])
    if name_of(made) != "arith.constant":
        return False
    value = made.attributes["value"]
    if isinstance(value, ir.DenseElementsAttr):
        if not value.is_splat:
            return False
        value = value.get_splat_value()
    text = str(value).split(" :")[0]
    return text in ("0", "false") or (text[0] == "0" and text[:2] != "0x" and float(text) == 0)
