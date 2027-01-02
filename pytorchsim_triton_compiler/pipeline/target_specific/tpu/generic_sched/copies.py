"""copies: what is loaded from a copy of a tile is loaded from the tile itself, as long as it holds the same bytes, and
what no op loads is not stored. A tile that a kernel broadcasts is written out once for every row it becomes, and each
reader then waits for all that the copy was made of. A read that is CARRIED keeps its buffer."""
from .order import ANY

_LOADS = ("vector.transfer_read", "affine.vector_load", "vector.load")
_STORES = ("vector.transfer_write", "affine.vector_store", "vector.store")


def plain_access(s, op, t):
    """The Access of an op that only loads or stores a vector, every byte of it, one after the other; None of any other.
    `t`: its Touch."""
    if op.name not in _LOADS + _STORES or t.unknown is not None or t.keyed or len(t.mem) != 1 or t.mem[0].span is None:
        return None
    at = int(op.name in _STORES)
    v = s.ir.VectorType(op.operands[0].type if at else op.results[0].type)
    if op.name.startswith("vector.transfer") and (
            len(op.operands) != len(s.ir.MemRefType(op.operands[at].type).shape) + 2
            or not all(s.ir.BoolAttr(b).value for b in op.attributes["in_bounds"])):
        return None
    return t.mem[0] if t.mem[0].span[2] == v.shape[0] * s.u.elem_bytes(v.element_type) else None


class _Places:
    """Ops by the bytes each is of."""

    def __init__(self, s):
        self.s, self.whole, self.of_root, self.spans, self.aliases = s, s.vlen // 8, {}, {}, {}

    def _registers(self, span):
        return range(span[1] // self.whole, (span[1] + span[2] - 1) // self.whole + 1)

    def add(self, op, a):
        self.spans[op] = a
        if a.root not in self.of_root:
            self.of_root[a.root] = {}
            self.aliases.clear()
        line = self.of_root[a.root].setdefault(a.span[0], {})
        for r in self._registers(a.span):
            line.setdefault(r, []).append(op)

    def drop(self, op):
        a = self.spans.pop(op)
        line = self.of_root[a.root][a.span[0]]
        for r in self._registers(a.span):
            line[r].remove(op)

    def meet(self, a):
        """Those that may share a byte with the access `a`."""
        out = {}
        if a.root not in self.aliases:
            self.aliases[a.root] = [r for r in self.of_root if a.root is ANY or a.root == r or self.s.may_alias(a.root, r)]
        for root in self.aliases[a.root]:
            for base, line in self.of_root[root].items():
                known = a.root == root and a.span is not None and a.span[0] == base
                for r in self._registers(a.span) if known else list(line):
                    for op in line.get(r, ()):
                        span = self.spans[op].span
                        if not known or (span[1] < a.span[1] + a.span[2] and a.span[1] < span[1] + span[2]):
                            out[op] = None
        return list(out)


def read_originals(s, module):
    """How many loads of `module` read another tile now, and how many stores went."""
    moved = gone = 0
    for f in [o for o in s.u.walk(module.operation) if o.name == "func.func"]:
        if len(list(f.regions[0].blocks)) == 1:         # what a block leaves in a tile no other reads
            m, g = _rewrite(s, f.regions[0].blocks[0])
            moved, gone = moved + m, gone + g
    return moved, gone


def _rewrite(s, block):
    from .....dialect.pytorchsim import native
    from .....support.ir_utils import attrs_of, producer
    from .....support.matmul import CARRIED
    spans, moved = native().Spans(), 0
    loaded, stored = _Places(s), _Places(s)     # loads and stores whose bytes are still what they loaded or stored
    first, unread = {}, {}                      # load -> the one it repeats; the stores no op has read yet
    dead = []
    for op in [o.operation for o in block.operations]:
        t = s.effects.touches(op, spans)
        if t.unknown is not None:
            return 0, 0
        one = plain_access(s, op, t)
        if one is not None and not one.writes:
            store = next((x for x in stored.meet(one) if stored.spans[x].span == one.span
                          and stored.spans[x].root == one.root), None)
            copied = None if store is None or CARRIED in op.attributes else first.get(producer(store.operands[0]))
            if copied is not None and copied in loaded.spans and copied.results[0].type == op.results[0].type:
                with s.ir.InsertionPoint(op):
                    new = s.ir.Operation.create(copied.name, results=[op.results[0].type], operands=list(copied.operands),
                                                attributes=attrs_of(copied), loc=op.location)
                op.results[0].replace_all_uses_with(new.results[0])
                op.erase()
                first[new] = copied
                moved += 1
                continue
            first[op] = op
            loaded.add(op, one)
        flying = [a for _, mem in t.signals for a in mem]
        for a in t.mem + flying:
            for x in stored.meet(a):
                if a.writes and one is not None and stored.spans[x].span == a.span and stored.spans[x].root == a.root:
                    if x in unread:             # written over before it was read
                        dead.append(x)
                else:
                    unread.pop(x, None)
                if a.writes:
                    stored.drop(x)
            if a.writes:
                for x in loaded.meet(a):
                    loaded.drop(x)
        if one is not None and one.writes and s.is_allocation(one.root):
            stored.add(op, one)
            unread[op] = None
    dead += [x for x in stored.spans if x in unread]
    for x in dead:
        x.erase()
    return moved, len(dead)
