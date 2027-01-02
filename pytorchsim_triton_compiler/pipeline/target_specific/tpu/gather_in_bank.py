"""gather_in_bank: a `pytorchsim.gather` along the axis inside each bank -- each bank's row gathered
in its registers by its index row (vrgather.vv); nothing crosses banks (lower_gather's axis other than 0). Of a row
longer than a register group, whose index is known here (known_row), each group is read from the groups it names."""

import operator

from ....support.bank_layout import bank_view, get_rows_per_lane
from ....support.ir_utils import const_index, elem_bits, loop_bounds, transfer_read, transfer_write, trip_count, zero_of
from ....support.register_groups import GROUPS, integer_view, register_group

import mlir.ir as ir  # noqa: E402


def _refuse(op, why):
    raise NotImplementedError(
        f"pytorchsim.gather cannot be lowered inside the banks ({why}); "
        f"materialize_layouts must not mint one this cannot take: {op}")


def lower_gather_in_bank(op, lanes, vlen, lmul, known=None):
    """A pytorchsim.gather along the one axis inside each lane's bank: each lane's row of the source
    gathered in its registers by the index row (vrgather.vv, at the wider of the element and the index,
    every index on the row it came from), into its row -- no lane crosses; past a group, `_gather_by_groups`, by the
    index's known_row `known`."""
    from mlir.dialects import arith, llvm
    from mlir.ir import Operation
    src, index, dst = op.operands[0], op.operands[1], op.operands[2]
    if any(ir.MemRefType(v.type).rank != 2 for v in (src, index, dst)) or ir.IntegerAttr(
            op.attributes["axis"]).value != 1:
        return _refuse(op, "a gather inside the lanes other than along a [lane, depth] "
                                "tile's depth")
    rows_per_lane = get_rows_per_lane(dst, lanes)
    span = ir.MemRefType(src.type).shape[1]
    if rows_per_lane is None or get_rows_per_lane(src, lanes) != rows_per_lane or get_rows_per_lane(index, lanes) != rows_per_lane or any(
            ir.MemRefType(v.type).shape[1] != span for v in (index, dst)):
        return _refuse(op, "its source, index and destination are not one bank shape")
    if span < 1 or rows_per_lane % span:
        return _refuse(op, f"a lane's bank of {rows_per_lane} elements is no whole number of the gathered "
                                f"axis' {span}, so an index of it names no row of its own")
    elt = ir.MemRefType(src.type).element_type
    ielt = ir.MemRefType(index.type).element_type
    ity, there, back = integer_view(elt)
    i64 = ir.IntegerType.get_signless(64)
    if rows_per_lane > span and rows_per_lane > 1 << (ity.width - 1):
        return _refuse(op, f"{rows_per_lane // span} rows in one lane's bank reach element {rows_per_lane - 1}, past "
                                f"what the i{ity.width} this gather reads its index at can name")
    wide = max(ity.width, elem_bits(ielt))
    if rows_per_lane * wide > GROUPS[-1] * vlen:
        cap = lmul * vlen // wide
        if rows_per_lane % cap:
            return _refuse(op, f"a lane's row of {rows_per_lane} is no whole number of "
                                    f"{cap}-element register groups")
        if rows_per_lane > 1 << (wide - 1):
            return _refuse(op, f"a lane's row of {rows_per_lane} reaches past what the i{wide} its index "
                                    f"windows are compared at can name")
        with ir.InsertionPoint(op):
            _gather_by_groups(src, index, dst, rows_per_lane, cap, span, lanes, lmul, wide, known)
        op.erase()
        return True
    whole, m = register_group(rows_per_lane, wide, vlen)
    with ir.InsertionPoint(op):
        src_bank, idx_bank, dst_bank = (bank_view(v, lanes) for v in (src, index, dst))
        row = ir.VectorType.get([rows_per_lane], elt)
        v = transfer_read(row, src_bank, [const_index(0), const_index(0)], zero_of(elt), True)
        k = transfer_read(ir.VectorType.get([rows_per_lane], ielt), idx_bank, [const_index(0), const_index(0)],
                          zero_of(ielt), True)
        iv = ir.VectorType.get([rows_per_lane], ity)
        if there:
            v = there(iv, v).result
        if ielt != ity:
            k = (arith.ExtSIOp if elem_bits(ielt) < ity.width else arith.TruncIOp)(iv, k).result
        if rows_per_lane > span:
            k = arith.AddIOp(k, _build_row_bases(iv, 0, span)).result
        sc = ir.VectorType.get([m * 64 // ity.width], ity, scalable=[True])
        poison = llvm.PoisonOp(sc).result
        put = lambda x: Operation.create("llvm.intr.vector.insert", results=[sc], operands=[poison, x],
                                         attributes={"pos": ir.IntegerAttr.get(i64, 0)}).results[0]
        got = llvm.call_intrinsic(sc, "llvm.riscv.vrgather.vv",
                                  [poison, put(v), put(k), arith.ConstantOp(i64, rows_per_lane).result], [], [])
        got = Operation.create("llvm.intr.vector.extract", results=[iv], operands=[got],
                               attributes={"pos": ir.IntegerAttr.get(i64, 0)}).results[0]
        if back:
            got = back(row, got).result
        transfer_write(got, dst_bank, [const_index(0), const_index(0)], True)
    op.erase()
    return True


_FOLDS = {"arith.addi": operator.add, "arith.subi": operator.sub, "arith.muli": operator.mul,
          "arith.xori": operator.xor, "arith.andi": operator.and_, "arith.ori": operator.or_}
_SAME = ("arith.index_cast", "arith.extsi", "arith.extui", "arith.trunci")


def known_row(index, lanes):
    """The numbers the one loop that writes the index tile `index` stores in the row of every lane, where they are made
    of constants and the loop's own count (_fold) and are places of the gathered axis; None where they are not, or
    another op may write the tile. Asked before the gathers are lowered, whose reads are of views of the tile."""
    made, rows = index.owner if isinstance(index, ir.OpResult) else None, get_rows_per_lane(index, lanes)
    if made is None or made.name != "memref.alloc" or not rows:
        return None
    users = [u.owner for u in index.uses]
    stores = [o for o in users if o.name == "affine.vector_store" and o.operands[1] == index]
    if len(stores) != 1 or any(o not in stores and not (o.name == "pytorchsim.gather" and o.operands[2] != index)
                               for o in users):
        return None
    store, loop = stores[0], stores[0].parent
    low, high, step = (loop_bounds(loop) if loop.name == "affine.for" else None) or (None,) * 3
    lane, outer = list(store.operands)[2:], loop.parent
    if (low, high) != (0, rows) or ir.VectorType(store.operands[0].type).shape != [step] or len(lane) != 2 or (
            ir.AffineMapAttr(store.attributes["map"]).value != ir.AffineMap.get_identity(2)):
        return None
    count = lane[1]
    if count != loop.regions[0].blocks[0].arguments[0] or outer.name != "affine.for" or trip_count(outer) != 1 or (
            lane[0] != outer.regions[0].blocks[0].arguments[0]):
        return None
    parts = [_fold(store.operands[0], count, first) for first in range(0, rows, step)]
    if any(part is None for part in parts):
        return None
    numbers, span = [n for part in parts for n in part], ir.MemRefType(index.type).shape[-1]
    return numbers if all(0 <= n < span for n in numbers) else None


def _fold(value, count, first):
    """The numbers of the vector (or the number, as a list of one) `value` where the loop variable `count` is `first`;
    None where it is made of anything but that, constants and their positions."""
    if value == count:
        return [first]
    op = value.owner if isinstance(value, ir.OpResult) else None
    n = ir.VectorType(value.type).shape[0] if isinstance(value.type, ir.VectorType) else 1
    if op is None:
        return None
    if op.name == "arith.constant":
        held = op.attributes["value"]
        if isinstance(held, ir.IntegerAttr):
            return [held.value]
        return [int(x) for x in ir.DenseIntElementsAttr(held)] if isinstance(held, ir.DenseIntElementsAttr) else None
    if op.name == "llvm.call_intrinsic" and ir.StringAttr(op.attributes["intrin"]).value == "llvm.riscv.vid":
        length = _fold(op.operands[1], count, first)
        return length and list(range(length[0]))
    if op.name == "llvm.intr.vector.extract":
        taken = _fold(op.operands[0], count, first) if ir.IntegerAttr(op.attributes["pos"]).value == 0 else None
        return taken and taken[:n]
    if op.name not in (*_FOLDS, *_SAME, "vector.broadcast"):
        return None
    taken = [_fold(x, count, first) for x in op.operands]
    if any(x is None for x in taken):
        return None
    if op.name in _FOLDS:
        return list(map(_FOLDS[op.name], *taken))
    return taken[0] * n if op.name == "vector.broadcast" and len(taken[0]) == 1 else taken[0]


def _gather_by_groups(src, index, dst, rows_per_lane, cap, span, lanes, lmul, wide, known):
    """A lane's row of `rows_per_lane` gathered `cap` elements (one LMUL-`lmul` group) at a time: each chunk of the
    destination takes, from every chunk of the source, the elements its index falls in (vrgather.vv). The
    index is moved onto its row and windowed at i`wide`; only its offset in a window narrows to the element. Of a
    `known` row, a chunk reads those its index names alone, and one whose elements keep their order is moved."""
    from mlir.dialects import arith, llvm
    from mlir.ir import Operation
    elt = ir.MemRefType(src.type).element_type
    ielt = ir.MemRefType(index.type).element_type
    ity, there, back = integer_view(elt)
    wty = ir.IntegerType.get_signless(wide)
    i64 = ir.IntegerType.get_signless(64)
    src_bank, idx_bank, dst_bank = (bank_view(v, lanes) for v in (src, index, dst))
    iv, wv, row = (ir.VectorType.get([cap], t) for t in (ity, wty, elt))
    sc = ir.VectorType.get([lmul * 64 // ity.width], ity, scalable=[True])
    splat = lambda ty, n: arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(
        ty, ir.IntegerAttr.get(ir.VectorType(ty).element_type, n))).result
    put = lambda x: Operation.create("llvm.intr.vector.insert", results=[sc], operands=[llvm.PoisonOp(sc).result, x],
                                     attributes={"pos": ir.IntegerAttr.get(i64, 0)}).results[0]
    at = lambda j: [const_index(0), const_index(j * cap)]
    for g in range(rows_per_lane // cap):
        named = None if known is None else [
            n + (g * cap + t) // span * span for t, n in enumerate(known[g * cap:(g + 1) * cap])]
        chunks = range(rows_per_lane // cap) if named is None else sorted({n // cap for n in named})
        if len(chunks) == 1 and named == list(range(chunks[0] * cap, (chunks[0] + 1) * cap)):
            transfer_write(transfer_read(row, src_bank, at(chunks[0]), zero_of(elt), True), dst_bank, at(g), True)
            continue
        k = transfer_read(ir.VectorType.get([cap], ielt), idx_bank, at(g), zero_of(ielt), True)
        if ielt != wty:
            k = arith.ExtSIOp(wv, k).result
        if rows_per_lane > span:
            k = arith.AddIOp(k, _build_row_bases(wv, g * cap, span)).result
        acc = splat(iv, 0)
        for j in chunks:
            v = transfer_read(row, src_bank, at(j), zero_of(elt), True)
            if there:
                v = there(iv, v).result
            lo, hi = splat(wv, j * cap), splat(wv, (j + 1) * cap)
            mine = arith.AndIOp(arith.CmpIOp(arith.CmpIPredicate.sge, k, lo).result,
                                arith.CmpIOp(arith.CmpIPredicate.slt, k, hi).result).result
            off = arith.SubIOp(k, lo).result
            if wty != ity:
                off = arith.TruncIOp(iv, off).result
            got = llvm.call_intrinsic(sc, "llvm.riscv.vrgather.vv",
                                      [llvm.PoisonOp(sc).result, put(v), put(off),
                                       arith.ConstantOp(i64, cap).result], [], [])
            got = Operation.create("llvm.intr.vector.extract", results=[iv], operands=[got],
                                   attributes={"pos": ir.IntegerAttr.get(i64, 0)}).results[0]
            acc = got if len(chunks) == 1 else arith.SelectOp(mine, got, acc).result
        transfer_write(back(row, acc).result if back else acc, dst_bank, at(g), True)


def _build_row_bases(ty, start, span):
    """Where each element of a `ty`-wide run beginning at bank offset `start` has its own row of `span`
    begin: the constant a row's own index is moved by to name an element of that row and no other."""
    from mlir.dialects import arith
    from mlir.ir import DenseElementsAttr, IntegerAttr, VectorType
    elt, n = VectorType(ty).element_type, VectorType(ty).shape[0]
    return arith.ConstantOp(ty, DenseElementsAttr.get(
        [IntegerAttr.get(elt, (start + t) // span * span) for t in range(n)], type=ty)).result
