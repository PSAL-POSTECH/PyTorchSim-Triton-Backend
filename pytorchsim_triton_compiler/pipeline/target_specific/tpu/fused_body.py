"""The body of a pytorchsim.fused_dot on the rows the matrix unit pops (tpu-lower-dot), one vector register an
instruction: a value of 32-bit elements is two vectors where one of 16-bit elements is one, and a cast between bf16
and f32 is the unit's unpack or pack."""
import mlir.ir as ir

from ....support.bank_layout import bank_layout, bank_view
from ....support.ir_utils import attrs_of, const_index, elem_bits, name_of, operand_segments, producer, transfer_read
from ....support.ir_utils import transfer_write, zero_of
from ....support.matmul import ArrayRefusal
from ....support.vector_loops import REDUCE_KIND, build_slice, build_two_shuffle, get_identity
from . import pack as lib_pack
from .pytorchsim_tpu import MiscPackOp, MiscUnpackHiOp, MiscUnpackLoOp

_CASTS = ("arith.extf", "arith.truncf")


class Row:
    """A row of lanes the pops reach: the body's values that are the same all along it, and its partial reductions."""

    def __init__(self, index, values, accs):
        self.index, self.values, self.accs = index, values, accs


class FusedBody:
    """The body of `op`, its operands viewed at the insertion point; `rows` rows of the product at a time, in vectors
    of the size of `word`, the product's `c` as its pops are added into it."""

    def __init__(self, op, lanes, rows, word, vl):
        self.op, self.rows, self.word, self.vl = op, rows, word, vl
        block = op.regions[0].blocks[0]
        _, _, _, n_out, n_in, _ = operand_segments(op)
        outs, ins = list(op.operands)[3:3 + n_out], list(op.operands)[3 + n_out:3 + n_out + n_in]
        maps = [ir.AffineMapAttr(m).value for m in ir.ArrayAttr(op.attributes["consumer_maps"])]
        args, ops = list(block.arguments), [o.operation for o in block.operations]
        self.sum, self.lane, self.column = args[0], args[-2], args[-1]
        whole = ir.AffineMap.get_identity(2)
        self.tiles = [(a, _Tile(op, v, lanes)) for a, v, m in zip(args[1:], ins, maps[n_out:]) if m == whole]
        self.scalars = [(a, v, m) for a, v, m in zip(args[1:], ins, maps[n_out:]) if m != whole]
        results = list(zip(ops[-1].operands, args[1 + n_in:], outs, maps))
        self.stored = [(v, _Tile(op, out, lanes)) for v, _, out, m in results if m == whole]
        self.reductions = [(producer(v), acc, out, m) for v, acc, out, m in results if m != whole]
        self.outputs = outs
        self.ops = [o for o in ops[:-1] if all(o != r[0] for r in self.reductions)]
        self.parts = self._get_parts(args, ops[:-1])
        self.uniform = self._get_uniform_values()

    def _get_parts(self, args, ops):
        """{value: the vectors its `rows` elements take}: as many for all the values ops join but the two sides of a
        cast between bf16 and f32, as the widest of them take."""
        group = {v: [v] for v in args + [r for o in ops for r in o.results]}
        for o in ops:
            joined = [v for v in [*o.operands, *o.results] if v in group]
            for v in joined[1:] if not _is_bf16_cast(o) else ():
                if group[v] is not group[joined[0]]:
                    group[joined[0]] += group[v]
                    for x in group[v]:
                        group[x] = group[joined[0]]
        width = lib_pack.WORD_BITS * ir.VectorType(self.word).shape[0]
        return {v: max(1, self.rows * max(elem_bits(_element(x.type)) for x in g) // width) for v, g in group.items()}

    def _get_uniform_values(self):
        """The values that are the same all along a row: of its lane index, its scalars and what is outside the body."""
        varying = {self.sum, self.column, *(a for a, _ in self.tiles), *(r[1] for r in self.reductions)}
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
            self._vector(acc), get_identity(combiner.name, _element(acc.type)))).result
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
        `at(k, each)` is where element k of them is in a tile, in units of `each` elements; `column()` the first's
        index."""
        from mlir.dialects import arith, vector
        values = dict(row.values)
        values[self.sum] = [_widen(s, ir.VectorType(self.word).shape[0]) for s in sums]
        values[self.sum] += values[self.sum][-1:] * (self.parts[self.sum] - len(sums))
        for a, tile in self.tiles:
            casts = all(_is_bf16_cast(u.owner) for u in a.uses)
            values[a] = tile.load(self._vector(a), self.parts[a], live, at, self.word if casts else None)
        if list(self.column.uses):
            ty = self._vector(self.column)
            first = vector.BroadcastOp(ty, arith.IndexCastOp(ty.element_type, column()).result).result
            step = vector.StepOp(ir.VectorType.get(ty.shape, ir.IndexType.get())).result
            first = arith.AddIOp(first, arith.IndexCastOp(ty, step).result).result
            values[self.column] = [first] + [arith.AddIOp(first, _constant(ty, k * ty.shape[0])).result
                                             for k in range(1, self.parts[self.column])]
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
                    x = _pad(x, own, get_identity(combiner.name, _element(acc.type)))
                operands = [row.accs[n], x] if not k else [x, row.accs[n]]
                row.accs[n] = ir.Operation.create(combiner.name, results=[x.type], operands=operands,
                                                  attributes=attrs_of(combiner)).results[0]

    def _vector(self, v):
        return ir.VectorType.get([self.rows // self.parts[v]], _element(v.type))

    def _set(self, values, v, vector):
        values[v] = [vector] * self.parts[v]

    def _get(self, values, v, parts):
        return values[v] if v in self.parts else values[v, parts]

    def _splat(self, values, v, parts):
        """`v`, a scalar from outside the body, as `parts` vectors."""
        from mlir.dialects import arith, vector
        if (v, parts) not in values:
            elem = _element(v.type)
            x = arith.IndexCastOp(elem, v).result if isinstance(v.type, ir.IndexType) else v
            values[v, parts] = [vector.BroadcastOp(ir.VectorType.get([self.rows // parts], elem), x).result] * parts

    def _build(self, o, values):
        """The op `o` of the body on `values`, an index as an i32."""
        from mlir.dialects import vector
        result, parts = o.results[0], self.parts[o.results[0]]
        operands = [self._get(values, v, parts) for v in o.operands]
        if _is_bf16_cast(o) and len(operands[0]) != parts:
            words = [vector.BitCastOp(self.word, x).result for x in operands[0]]
            if o.name == "arith.extf":
                words = [made(self.word, w, self.vl).result for w in words for made in (MiscUnpackLoOp, MiscUnpackHiOp)]
            else:
                words = [MiscPackOp(self.word, *words[k:k + 2]).result for k in range(0, len(words), 2)]
            values[result] = [vector.BitCastOp(self._vector(result), w).result for w in words]
            return
        if o.name in ("arith.index_cast", "arith.index_castui"):
            if _element(o.operands[0].type) != _element(result.type):
                raise ArrayRefusal(f"an index of more than 32 bits in the body of a fused dot: {o}")
            values[result] = operands[0]
            return
        made = [ir.Operation.create(o.name, results=[self._vector(r) for r in o.results],
                                    operands=[x[k] for x in operands], attributes=attrs_of(o))
                for k in range(1 if result in self.uniform else parts)]
        for n, r in enumerate(o.results):
            values[r] = [m.results[n] for m in made] * (parts // len(made))


class _Tile:
    """An operand of the body indexed as the product is, by its bank and, where that is whole words, as words."""

    def __init__(self, op, v, lanes):
        c, ty = op.operands[2], ir.MemRefType(v.type)
        if list(ty.shape) != list(ir.MemRefType(c.type).shape) or bank_layout(v) != bank_layout(c):
            raise ArrayRefusal(f"an operand of a fused dot's body is not laid out as the product is: {op}")
        self.view, self.elem = bank_view(v, lanes), ty.element_type
        self.words = (lib_pack.pack(self.view, op) if isinstance(self.elem, ir.BF16Type)
                      and lib_pack.whole_words(self.view) else None)

    def load(self, ty, parts, live, at, word):
        """Its elements as `parts` vectors `ty`, or as words where `word` is given and they are whole."""
        out, size = [], ty.shape[0]
        for k in range(parts):
            own = max(1, min(size, live - k * size))
            if word is not None and self.words is not None and own == size:
                out.append(transfer_read(word, self.words, at(k * size // 2, 2),
                                         zero_of(ir.VectorType(word).element_type), True))
                continue
            first = at(min(k * size, live - 1), 1)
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
                transfer_write(cast.operands[0], self.words, at(k * size // 2, 2), True)
                continue
            x = x if own == size else build_slice(x, 0, own, self.elem, None)
            transfer_write(x, self.view, at(k * size, 1), True)


def _is_bf16_cast(o):
    if name_of(o) not in _CASTS:
        return False
    a, b = _element(o.operands[0].type), _element(o.results[0].type)
    return any(isinstance(x, ir.BF16Type) and isinstance(y, ir.F32Type) for x, y in ((a, b), (b, a)))


def _element(ty):
    """The element type of the body's vectors of the scalar type `ty`: an index is an i32."""
    return ir.IntegerType.get_signless(32) if isinstance(ty, ir.IndexType) else ty


def _constant(ty, value):
    from mlir.dialects import arith
    return arith.ConstantOp(ty, ir.DenseElementsAttr.get_splat(ty, ir.IntegerAttr.get(ty.element_type, value))).result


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
