"""Vector ops on more registers than their unit serves in a cycle, cut into ops on as many as it does. The core issues
in order: an instruction keeps everything behind it waiting until the last register of its group has issued, whatever
slots of the other units stay empty meanwhile; its parts take their places in the order one by one (scheduler.Sched.run:
the loops are unrolled, no block is ordered yet).

A value cut into parts stays in them. A reader cut alike takes the part it is of, one on more registers the parts
joined (a vector.shuffle marked PART: registers of one group, no instruction), one on fewer a part of a part. An op
under a mask stays whole, as its parts would need the mask shifted, and so does one whose value a select alone takes
where its mask holds: llc makes the two one instruction. A value all of whose parts are the same (a constant, a scalar
in every element, one register copied) is made once."""
import mlir.ir as ir

from .....support.ir_utils import attrs_of, const_index, const_int, elem_bits, producer, walk

PART = "pytorchsim.part"
LOADS = {"affine.vector_load", "vector.load", "vector.transfer_read"}
STORES = {"affine.vector_store", "vector.store", "vector.transfer_write"}
ARITHMETIC = {"math.absf", "math.fma"} | {"arith." + x for x in (
    "addf", "subf", "mulf", "divf", "negf", "maximumf", "minimumf", "maxnumf", "minnumf", "addi", "subi", "muli",
    "maxsi", "minsi", "maxui", "minui", "andi", "ori", "xori", "shli", "shrsi", "shrui", "select", "extf", "truncf",
    "extsi", "extui", "trunci", "sitofp", "uitofp", "fptosi", "fptoui")}
QUEUED = {"pytorchsim_tpu.eup.push", "pytorchsim_tpu.eup.pop"}
UNMASKED = {"arith.extf", "arith.truncf"} | QUEUED      # instructions of other units, which have no form under a mask


def largest_group(served):
    """The widest register group (a power of two) of which a unit that serves `served` registers a cycle takes all in
    one."""
    return 1 << (int(served).bit_length() - 1)


def arithmetic_group(issue):
    """The widest register group the vector ALU of `issue` (scheduler.issue_model) takes in a cycle, None when the
    machine does not say."""
    return largest_group(issue["valu_slots"]) if issue.get("valu_slots") else None


def store_group(issue):
    """The widest register group the scratchpad of `issue` (scheduler.issue_model) takes of a store in a cycle, None when
    the machine does not say."""
    if not issue.get("spad_ports"):
        return None
    _, stores, both = issue["spad_ports"]
    return largest_group(min(stores, both))


def same_registers(op):
    """Whether `op` only names registers that hold its value already: parts of a group joined or taken (PART), the first
    registers of a group under a scalable type or a fixed one."""
    if op.name in ("llvm.intr.vector.insert", "llvm.intr.vector.extract"):
        return ir.IntegerAttr(op.attributes["pos"]).value == 0
    return PART in op.attributes


def run(module, vlen, issue):
    """Every block of `module` with its ops cut to what the units of `issue` (scheduler.issue_model) serve a cycle:
    loads and stores the scratchpad's ports, arithmetic, and what it gives the exp unit and takes from it, the vector
    ALU's slots. {op name: ops cut}."""
    most = {}
    if issue.get("spad_ports"):
        loads, _, both = issue["spad_ports"]
        most.update(dict.fromkeys(LOADS, largest_group(min(loads, both))))
        most.update(dict.fromkeys(STORES, store_group(issue)))
    if arithmetic_group(issue):
        most.update(dict.fromkeys(ARITHMETIC | QUEUED, arithmetic_group(issue)))
    count = {}
    for block in [b for o in walk(module.operation) for r in o.regions for b in r.blocks]:
        _Cut(vlen, most, count).run(block)
    return count


def get_vector(v):
    """(elements, element type) of a vector of one fixed dimension, else None."""
    if not isinstance(v.type, ir.VectorType):
        return None
    t = ir.VectorType(v.type)
    return (t.shape[0], t.element_type) if t.rank == 1 and not t.scalable else None


class _Cut:
    """The ops of one block cut; `most`: op name -> registers, `count`: op name -> ops cut so far."""

    def __init__(self, vlen, most, count):
        self.vlen, self.most, self.count = vlen, most, count
        self.parts = {}     # a value -> its parts, all of one size
        self.made = {}      # (name, operands, type, attributes) of an op that touches nothing -> its value

    def run(self, block):
        whole = []
        for op in [o.operation for o in block.operations]:
            self.loc, self.ip = op.location, ir.InsertionPoint(op)
            n = self.get_elements(op)
            if n:
                self.cut(op, n)
            elif op.name == "arith.bitcast" and op.operands[0] in self.parts:
                element = get_vector(op.results[0])[1]
                self.parts[op.results[0]] = [
                    self.make(op.name, [p], ir.VectorType.get([get_vector(p)[0]], element))
                    for p in self.parts[op.operands[0]]]
            else:
                for i, v in enumerate(op.operands):
                    if v in self.parts:
                        op.operands[i] = self.join(self.parts[v])
                continue
            whole.append(op)
            for r in op.results:        # what a block inside this one reads
                for reader, i in [(u.owner.operation, u.operand_number) for u in r.uses]:
                    if reader.block != block:
                        reader.operands[i] = self.join(self.parts[r])
        for op in reversed(whole):
            op.erase()

    def get_elements(self, op):
        """The elements a part of `op` takes, None when it stays whole: it is on no more registers than its unit serves
        (a conversion counted where it is wider), holds a mask or another form of vector, is one instruction with the
        select that reads it, or its parts could not be joined two by two."""
        most = self.most.get(op.name)
        types = [get_vector(v) for v in (*op.operands, *op.results) if isinstance(v.type, ir.VectorType)]
        if not most or not types or None in types or self.takes_a_mask(op):
            return None
        n, bits = types[0][0], [elem_bits(e) for _, e in types]
        per = most * self.vlen // max(bits)
        whole = min(bits) < 8 or n <= per or n % per or (n // per) & (n // per - 1) or not self.is_last_dimension(op)
        return None if whole else per

    @staticmethod
    def takes_a_mask(op):
        """Whether a select alone reads what `op` makes, and takes it where its mask holds."""
        uses = list(op.results[0].uses) if len(op.results) == 1 and op.name not in UNMASKED else []
        reader = uses[0].owner.operation if len(uses) == 1 else None
        return reader is not None and reader.name == "arith.select" and uses[0].operand_number == 1 \
            and isinstance(reader.operands[0].type, ir.VectorType)

    @staticmethod
    def is_last_dimension(op):
        """Whether `op`, if it is an access, goes along the last dimension of its buffer."""
        if not op.name.startswith("vector.transfer_"):
            return True
        m = ir.AffineMapAttr(op.attributes["permutation_map"]).value
        return m == ir.AffineMap.get_minor_identity(m.n_dims, 1)

    def cut(self, op, per):
        n = get_vector(op.results[0] if len(op.results) else op.operands[0])[0]
        attrs = attrs_of(op)
        self.count[op.name] = self.count.get(op.name, 0) + 1
        parts = []
        for at in range(0, n, per):
            operands, moved = self.move(op, at) if op.name in LOADS | STORES else (list(op.operands), {})
            operands = [self.get(v, at, per) if isinstance(v.type, ir.VectorType) else v for v in operands]
            types = [ir.VectorType.get([per], get_vector(r)[1]) for r in op.results]
            if op.name in ARITHMETIC:
                parts.append(self.make(op.name, operands, types[0], attrs))
            else:
                parts += list(ir.Operation.create(op.name, results=types, operands=operands, loc=self.loc, ip=self.ip,
                                                  attributes=dict(attrs, **moved)).results)
        if parts:
            self.parts[op.results[0]] = parts

    def move(self, op, at):
        """The operands and the changed attributes of the access `op` moved `at` elements along its last dimension."""
        operands = list(op.operands)
        if not at:
            return operands, {}
        if op.name.startswith("affine."):
            m = ir.AffineMapAttr(op.attributes["map"]).value
            index = list(m.results)
            index[-1] = index[-1] + at
            return operands, {"map": ir.AffineMapAttr.get(ir.AffineMap.get(m.n_dims, m.n_symbols, index))}
        base = 1 if op.name in STORES else 0
        last = base + ir.MemRefType(operands[base].type).rank
        with self.ip, self.loc:
            from mlir.dialects import arith
            c = const_int(operands[last])
            operands[last] = (const_index(c + at) if c is not None else
                              arith.AddIOp(operands[last], const_index(at)).result)
        return operands, {}

    def get(self, v, at, n):
        """The elements [at, at + n) of `v`, in registers of their own."""
        whole, element = get_vector(v)
        if v in self.parts:
            size = whole // len(self.parts[v])
            if n < size:
                return self.get(self.parts[v][at // size], at % size, n)
            return self.join(self.parts[v][at // size:(at + n) // size])
        if n == whole:
            return v
        op, ty = producer(v), ir.VectorType.get([n], element)
        if op is not None and op.name == "arith.constant" and ir.DenseElementsAttr(op.attributes["value"]).is_splat:
            one = ir.DenseElementsAttr(op.attributes["value"]).get_splat_value()
            return self.make(op.name, [], ty, {"value": ir.DenseElementsAttr.get_splat(ty, one)})
        if op is not None and op.name == "vector.broadcast" and not isinstance(op.operands[0].type, ir.VectorType):
            return self.make(op.name, [op.operands[0]], ty)
        if op is not None and op.name == "arith.bitcast":
            return self.make(op.name, [self.get(op.operands[0], at, n)], ty)
        copied = self.get_copied(op, element) if op is not None else None
        if copied is not None and n % get_vector(copied)[0] == 0:
            return self.join([copied] * (n // get_vector(copied)[0]))
        mask = {"mask": ir.DenseI64ArrayAttr.get(list(range(at, at + n)))}
        return self.make("vector.shuffle", [v, v], ty, dict(mask, **self.mark(at, element)))

    def mark(self, at, element):
        """PART for a part that begins with the element `at` of its group; nothing where that one is inside a register:
        it is moved."""
        return {} if at * elem_bits(element) % self.vlen else {PART: ir.UnitAttr.get()}

    def get_copied(self, op, element):
        """The register each of the group's `op` takes its value from is a copy of (lower_lane_broadcast), else None."""
        if op.name != "llvm.intr.vector.extract" or ir.IntegerAttr(op.attributes["pos"]).value:
            return None
        copies, group = [], producer(op.operands[0])
        while group is not None and group.name == "llvm.intr.vector.insert":
            into, part = group.operands
            copies.append(part)
            group = producer(into)
        one = ir.VectorType(copies[0].type) if copies else None
        per = self.vlen // elem_bits(element)
        if one is None or not one.scalable or one.shape[0] * self.vlen // 64 != per or len(set(copies)) > 1 \
                or len(copies) * one.shape[0] != ir.VectorType(op.operands[0].type).shape[0]:
            return None
        return self.make("llvm.intr.vector.extract", [copies[0]], ir.VectorType.get([per], element),
                         {"pos": ir.IntegerAttr.get(ir.IntegerType.get_signless(64), 0)})

    def join(self, parts):
        """`parts` in one register group: neighbours joined two by two. A part joined to itself is a copy, which moves
        data."""
        while len(parts) > 1:
            n, element = get_vector(parts[0])
            ty = ir.VectorType.get([2 * n], element)
            mask = {"mask": ir.DenseI64ArrayAttr.get(list(range(2 * n)))}
            parts = [self.make("vector.shuffle", [a, b], ty, mask if a == b else dict(mask, **self.mark(n, element)))
                     for a, b in zip(parts[::2], parts[1::2])]
        return parts[0]

    def make(self, name, operands, ty, attributes=None):
        """The value of an op that touches nothing, made once a block."""
        key = (name, tuple(operands), ty, tuple(sorted((k, str(a)) for k, a in (attributes or {}).items())))
        if key not in self.made:
            self.made[key] = ir.Operation.create(name, results=[ty], operands=list(operands),
                                                 attributes=attributes or {}, loc=self.loc, ip=self.ip).results[0]
        return self.made[key]
