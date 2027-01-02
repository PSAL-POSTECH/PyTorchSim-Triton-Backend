"""The body of a pytorchsim.fused_dot on the rows the matrix unit pops (tpu-lower-dot), one vector register an
instruction (register_parts)."""
import mlir.ir as ir

from ....support.bank_layout import bank_and_base, bank_strides
from ....support.ir_utils import attrs_of, const_index, is_held_row, name_of, operand_segments, producer
from ....support.ir_utils import transfer_read, transfer_write, zero_of
from ....support.matmul import ArrayRefusal
from ....support.vector_loops import REDUCE_KIND, build_slice, build_two_shuffle, get_identity
from . import pack as lib_pack
from .register_parts import INDEX_CASTS, build_in_parts, build_steps, count_parts, get_element, is_bf16_cast


class Row:
    """A row of lanes the pops reach: the body's values that are the same all along it, and its partial reductions."""

    def __init__(self, index, values, accs):
        self.index, self.values, self.accs = index, values, accs


class FusedBody:
    """The body of `op`, its operands viewed at the insertion point; `rows` rows of the product at a time, in vectors
    of the size of `word`, the product's `c` as its pops are added into it."""

    def __init__(self, op, lanes, rows, word):
        self.op, self.rows, self.word = op, rows, word
        self.vlen = lib_pack.WORD_BITS * ir.VectorType(word).shape[0]
        block = op.regions[0].blocks[0]
        _, _, _, n_out, n_in, _ = operand_segments(op)
        outs, ins = list(op.operands)[3:3 + n_out], list(op.operands)[3 + n_out:3 + n_out + n_in]
        maps = [ir.AffineMapAttr(m).value for m in ir.ArrayAttr(op.attributes["consumer_maps"])]
        args, ops = list(block.arguments), [o.operation for o in block.operations]
        self.sum, self.lane, self.column = args[0], args[-2], args[-1]
        whole = ir.AffineMap.get_identity(2)
        self.tiles = [(a, _Tile(op, v, lanes)) for a, v, m in zip(args[1:], ins, maps[n_out:]) if m == whole]
        self.held = [(a, _HeldRow(v, lanes)) for a, v, m in zip(args[1:], ins, maps[n_out:]) if is_held_row(m)]
        self.scalars = [(a, v, m) for a, v, m in zip(args[1:], ins, maps[n_out:]) if m != whole and not is_held_row(m)]
        results = list(zip(ops[-1].operands, args[1 + n_in:], outs, maps))
        self.stored = [(v, _Tile(op, out, lanes)) for v, _, out, m in results if m == whole]
        self.reductions = [(producer(v), acc, out, m) for v, acc, out, m in results if m != whole]
        self.outputs = outs
        self.ops = [o for o in ops[:-1] if all(o != r[0] for r in self.reductions)]
        self.parts = count_parts(ops[:-1], args + [r for o in ops[:-1] for r in o.results], rows, self.vlen)
        self.uniform = self._get_uniform_values()

    def _get_uniform_values(self):
        """The values that are the same all along a row: of its lane index, its scalars and what is outside the body."""
        varying = {self.sum, self.column, *(a for a, _ in self.tiles + self.held), *(r[1] for r in self.reductions)}
        for o in self.ops:
            if any(v in varying for v in o.operands):
                varying.update(o.results)
        return set(self.parts) - varying

    def open_row(self, n, at=None):
        """The Row of lane tile `n`, `at` its index where that is a value, built at the insertion point."""
        from mlir.dialects import affine, arith, memref, vector
        from ....contract import machine
        from ....dialect.pytorchsim import LaneIdOp
        index = const_index(n) if at is None else at
        values = {}
        for a, v, m in self.scalars:
            elem = ir.MemRefType(v.type).element_type
            if ir.MemRefType(v.type).shape:
                x = affine.AffineVectorLoadOp(ir.VectorType.get([1], elem), v, _index_of(m, index), _identity_of(m))
            else:
                x = memref.LoadOp(v, [])
            self._set(values, a, vector.BroadcastOp(self._vector(a), x.result).result)
        if list(self.lane.uses):
            ty = self._vector(self.lane)
            first = arith.MulIOp(index, const_index(machine.VECTORLANE_SIZE)).result
            first = vector.BroadcastOp(ty, arith.IndexCastOp(ty.element_type, first).result).result
            lane = LaneIdOp(ty, machine.VECTORLANE_SIZE).result
            self._set(values, self.lane, arith.AddIOp(first, lane).result)
        for o in self.ops:
            for v in o.operands:
                if v not in self.parts:
                    self._splat(values, v, self.parts[o.results[0]])
        for combiner, acc, _, _ in self.reductions:
            for v in combiner.operands:
                if v not in self.parts:
                    self._splat(values, v, self.parts[acc])
        for o in self.ops:
            if all(r in self.uniform for r in o.results):
                self._build(o, values)
        accs = [arith.ConstantOp(self._vector(acc), ir.DenseElementsAttr.get_splat(
            self._vector(acc), get_identity(combiner.name, get_element(acc)))).result
            for combiner, acc, _, _ in self.reductions]
        return Row(index, values, accs)

    def close_row(self, row):
        """Each reduction of `row` folded and stored, at the insertion point."""
        from mlir.dialects import affine, vector
        for (combiner, _, out, m), acc in zip(self.reductions, row.accs):
            elem = ir.VectorType(acc.type).element_type
            got = vector.ReductionOp(elem, vector.CombiningKind[REDUCE_KIND[combiner.name]], acc).result
            got = vector.BroadcastOp(ir.VectorType.get([1], elem), got).result
            affine.AffineVectorStoreOp(got, out, _index_of(m, row.index), _identity_of(m))

    def build(self, sums, row, live, at, column):
        """The body on `sums`, `rows` rows of the product of which the first `live` are its own, one vector a pop.
        The registers past the `live` rows, which no pop fills, repeat the last one.
        `at(k, each, step, base)` is where element k of them is in a tile whose lane rounds are `step` elements apart, in
        units of `each` elements from `base`; `column()` the first's index."""
        from mlir.dialects import arith, vector
        values = dict(row.values)
        values[self.sum] = [_widen(s, ir.VectorType(self.word).shape[0]) for s in sums]
        values[self.sum] += values[self.sum][-1:] * (self.parts[self.sum] - len(sums))
        for a, tile in self.tiles:
            casts = all(is_bf16_cast(u.owner) for u in a.uses)
            values[a] = tile.load(self._vector(a), self.parts[a], live, at, self.word if casts else None)
        for a, held in self.held:
            first = column()
            values[a] = held.load(self._vector(a), self.parts[a], live, lambda k, _each, _step, base: [
                const_index(0), arith.AddIOp(first if base is None else arith.AddIOp(first, base).result,
                                             const_index(k)).result], None)
        if list(self.column.uses):
            ty = self._vector(self.column)
            first = vector.BroadcastOp(ty, arith.IndexCastOp(ty.element_type, column()).result).result
            values[self.column] = [arith.AddIOp(first, step).result
                                   for step in build_steps(self.rows, self.parts[self.column], ty.element_type)]
        for o in self.ops:
            if not all(r in self.uniform for r in o.results):
                self._build(o, values)
        for v, tile in self.stored:
            tile.store(self._get(values, v, None), live, at)
        for n, (combiner, acc, _, _) in enumerate(self.reductions):
            k = list(combiner.operands).index(acc)
            size = self._vector(acc).shape[0]
            for i, x in enumerate(self._get(values, combiner.operands[1 - k], self.parts[acc])):
                own = min(size, live - i * size)
                if own <= 0:
                    break
                if own < size:
                    x = _pad(x, own, get_identity(combiner.name, get_element(acc)))
                operands = [row.accs[n], x] if not k else [x, row.accs[n]]
                row.accs[n] = ir.Operation.create(combiner.name, results=[x.type], operands=operands,
                                                  attributes=attrs_of(combiner)).results[0]

    def _vector(self, v):
        return ir.VectorType.get([self.rows // self.parts[v]], get_element(v))

    def _set(self, values, v, vector):
        values[v] = [vector] * self.parts[v]

    def _get(self, values, v, parts):
        return values[v] if v in self.parts else values[v, parts]

    def _splat(self, values, v, parts):
        """`v`, a scalar from outside the body, as `parts` vectors."""
        from mlir.dialects import arith, vector
        if (v, parts) not in values:
            elem = get_element(v)
            x = arith.IndexCastOp(elem, v).result if isinstance(v.type, ir.IndexType) else v
            values[v, parts] = [vector.BroadcastOp(ir.VectorType.get([self.rows // parts], elem), x).result] * parts

    def _build(self, o, values):
        """The op `o` of the body on `values`, an index as an i32."""
        parts = self.parts[o.results[0]]
        if o.name in INDEX_CASTS and get_element(o.operands[0]) != get_element(o.results[0]):
            raise ArrayRefusal(f"an index of another width than its readers' in the body of a fused dot: {o}")
        operands = [self._get(values, v, parts) for v in o.operands]
        values.update(zip(o.results, build_in_parts(o, operands, parts, self.rows, self.vlen)))


class _Tile:
    """An operand of the body indexed as the product is, by its bank and, where that is whole words, as words: a tile of
    its own or one that lies in a scratchpad argument's slot."""

    def __init__(self, op, v, lanes):
        c, ty = op.operands[2], ir.MemRefType(v.type)
        self.step, minor = bank_strides(v)
        if list(ty.shape) != list(ir.MemRefType(c.type).shape) or minor != 1:
            raise ArrayRefusal(f"an operand of a fused dot's body is not laid out as the product is: {op}")
        (self.view, base), self.elem = bank_and_base(v, lanes), ty.element_type
        self.words, self.bases = None, {1: base}
        if isinstance(self.elem, ir.BF16Type) and lib_pack.whole_words(self.view) and not self.step % 2:
            self.words, self.bases[2] = lib_pack.pack(self.view, op), bank_and_base(v, lanes, 2)[1]

    def load(self, ty, parts, live, at, word):
        """Its elements as `parts` vectors `ty`, or as words where `word` is given and they are whole."""
        out, size = [], ty.shape[0]
        for k in range(parts):
            own = max(1, min(size, live - k * size))
            if word is not None and self.words is not None and own == size:
                out.append(transfer_read(word, self.words, self._place(at, k * size // 2, 2),
                                         zero_of(ir.VectorType(word).element_type), True))
                continue
            first = self._place(at, min(k * size, live - 1), 1)
            got = transfer_read(ir.VectorType.get([own], self.elem), self.view, first, zero_of(self.elem), True)
            out.append(_widen(got, size))
        return out

    def store(self, vectors, live, at):
        size = ir.VectorType(vectors[0].type).shape[0]
        for k, x in enumerate(vectors):
            own = min(size, live - k * size)
            cast = producer(x)
            if own <= 0:
                return
            if own == size and self.words is not None and name_of(cast) == "vector.bitcast":
                transfer_write(cast.operands[0], self.words, self._place(at, k * size // 2, 2), True)
                continue
            x = x if own == size else build_slice(x, 0, own, self.elem, None)
            transfer_write(x, self.view, self._place(at, k * size, 1), True)

    def _place(self, at, k, each):
        return at(k, each, self.step, self.bases[each])


class _HeldRow(_Tile):
    """An operand of the body indexed along a lane's row of the product alone, which every lane holds."""

    def __init__(self, v, lanes):
        (self.view, base), self.elem, self.step = bank_and_base(v, lanes), ir.MemRefType(v.type).element_type, None
        self.words, self.bases = None, {1: base}


def _widen(x, size):
    """`x` as a vector of `size` elements, those past its own its first."""
    n, elem = ir.VectorType(x.type).shape[0], ir.VectorType(x.type).element_type
    return x if n == size else build_two_shuffle(x, x, elem, [k if k < n else 0 for k in range(size)], None)


def _pad(x, own, identity):
    """`x` with its elements from `own` on the `identity`."""
    from mlir.dialects import arith
    ty = ir.VectorType(x.type)
    size = ty.shape[0]
    rest = arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(ty, identity)).result
    return build_two_shuffle(x, rest, ty.element_type, [k if k < own else size + k for k in range(size)], None)


def _index_of(m, row):
    """The indices of an operand whose map `m` has the lanes' dim first, or constants alone, at the lane tile `row`."""
    return [row if isinstance(e, ir.AffineDimExpr) else const_index(0) for e in m.results]


def _identity_of(m):
    return ir.AffineMapAttr.get(ir.AffineMap.get_identity(len(m.results)))
