"""Which instruction an op is: the form of the encodings a unit declaration occupies and names the ops it is driven by
through the generic call. Data only (no MLIR, no scheduler code): the body (scheduler.py), the declarations
(units/<name>.py) and the offline check (tools/sched_oracle/declcheck) read the same values.

An instruction of the VCIX dialect is an op `vcix.<form>` with an `opcode` attribute and, by its form, some of the
instruction's fields as attributes (FIELDS). A unit model tells its instructions apart by a mask over the word
(cp::Encoding{match, mask}): the form and the opcode always (funct3, funct6, vm), and for some instructions one more
field -- the Coprocessor's tpu::Sfu tells vsin / vcos / vlog / vatan apart by the field at 19:15 of sf.vc.v.iv 2
(FUNCTION_FIELD = 0xFE0FF07F, sfu.hpp:35-41), and tpu::Misc its unpack_lo / unpack_hi by the same field, 8 / 9, of the
very same sf.vc.v.iv 2 (FIELD, misc.hpp:29, 39-40). An Encoding states that: the form's op, the opcode, and for each
field the mask reads, the values it takes. A field it does not state is any value (not in the mask)."""

from collections import namedtuple

FIELDS = {"imm": 5, "rd": 5, "rs2": 5}
"""The VCIX instruction fields an op of the VCIX dialect carries as attributes, by their width in bits: `imm` the
field at 19:15 (an immediate, signed in the op's attribute: the instruction holds its low 5 bits), `rd` the field at
11:7 of the forms that write no register, `rs2` the field at 24:20 of the forms that read none. Facts of the VCIX
instruction format (the SiFive VCIX encoding), not of any unit."""


def decoded(field, value):
    """The bits of `field` an instruction holds for the attribute value `value` (an imm of -16..15 is 5 bits)."""
    return int(value) & ((1 << FIELDS[field]) - 1)


def values_of(attrs):
    """{"opcode": n, field: its bits} of an instruction whose attributes are `attrs` (name -> int): what an Encoding
    is matched against. Attributes that are not VCIX fields are not read."""
    out = {"opcode": int(attrs["opcode"])}
    for f in FIELDS:
        if f in attrs:
            out[f] = decoded(f, attrs[f])
    return out


class Encoding(namedtuple("Encoding", "op opcode fields")):
    """op: the VCIX dialect op ('vcix.<form>'); opcode; fields: ((field, frozenset of its values), ...) sorted, the
    fields the unit's mask reads beyond the form and the opcode (empty: any value of every field)."""
    __slots__ = ()

    def covers(self, op, values):
        """Whether the instruction `op` (its dialect op name) with `values` (values_of) is one of this encoding's."""
        if op != self.op or values.get("opcode") != self.opcode:
            return False
        return all(values.get(f) in allowed for f, allowed in self.fields)

    def overlaps(self, other):
        """Whether one instruction can be both this encoding's and `other`'s."""
        if self.op != other.op or self.opcode != other.opcode:
            return False
        mine, theirs = dict(self.fields), dict(other.fields)
        return all(mine[f] & theirs[f] for f in set(mine) & set(theirs))

    def within(self, other):
        """Whether every instruction of this encoding is one of `other`'s."""
        if self.op != other.op or self.opcode != other.opcode:
            return False
        mine = dict(self.fields)
        return all(f in mine and mine[f] <= allowed for f, allowed in other.fields)

    def __str__(self):
        more = "".join("{%s=%s}" % (f, ",".join(str(v) for v in sorted(vs))) for f, vs in self.fields)
        return "%s#%d%s" % (self.op, self.opcode, more)


def encoding(op, opcode, **fields):
    """An Encoding: `op` 'vcix.<form>', `opcode`, and per field (FIELDS) the value or the values the unit's mask
    takes."""
    if not op.startswith("vcix."):
        raise ValueError("encoding %r: an encoding is a VCIX dialect op, 'vcix.<form>'" % op)
    got = []
    for f, vs in sorted(fields.items()):
        if f not in FIELDS:
            raise ValueError("encoding %s#%d: %r is no VCIX field (%s)" % (op, opcode, f, ", ".join(sorted(FIELDS))))
        vs = frozenset([vs] if isinstance(vs, int) else vs)
        bad = sorted(v for v in vs if not 0 <= v < (1 << FIELDS[f]))
        if not vs or bad:
            raise ValueError("encoding %s#%d: %s takes values of %d bits, not %s"
                             % (op, opcode, f, FIELDS[f], bad or "none"))
        got.append((f, vs))
    return Encoding(op, int(opcode), tuple(got))


def find(table, op, values):
    """The value of `table` (keys: op names and Encodings) for the op named `op`: its name's entry, else, for an
    instruction (`values`: values_of, None when the op carries no opcode), the entry of the Encoding that covers
    it. None when there is none."""
    got = table.get(op)
    if got is not None or values is None:
        return got
    for k, v in table.items():
        if isinstance(k, Encoding) and k.covers(op, values):
            return v
    return None


def name_of(op, values):
    """An op's name in reports: its name, and for an instruction its opcode and fields ('vcix.v.iv#2{imm=8}')."""
    if values is None:
        return op
    more = "".join("{%s=%d}" % (f, values[f]) for f in sorted(FIELDS) if f in values)
    return "%s#%d%s" % (op, values["opcode"], more)
