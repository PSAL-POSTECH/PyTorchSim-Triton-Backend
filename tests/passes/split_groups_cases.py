"""generic_sched.split_groups: a vector op on more registers than its unit serves in a cycle becomes ops on as many as it does, and
the block still stores the same values. What a block stores is worked out element by element before the pass and after it (_stores).
    python3 tests/passes/split_groups_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import scheduler, split_groups  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import const_int, producer, walk  # noqa: E402

VLEN = 512
CORE = {"spad_ports": (3, 2, 4), "valu_slots": 4}      # loads and stores go two registers a cycle, arithmetic four
ROW = "memref<4x256xf32, 1>"
PACK, UNPACK_LO, UNPACK_HI = ("pytorchsim_tpu.misc." + x for x in ("pack", "unpack_lo", "unpack_hi"))


class _Word(tuple):
    """The two bf16 a word of 32 bits holds, the lower first."""


def _module(body, more=""):
    """A function of two rows of f32, a scalar, a mask and a register group, `body` in it."""
    return ir.Module.parse(f"""module {{
  func.func @f(%x: {ROW}, %y: {ROW}, %s: f32, %m: vector<128xi1>, %g: vector<[8]xf32>) {{
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %two = arith.constant dense<2.0> : vector<128xf32>
{body}
    return
  }}
}}
""")


def _vector(v):
    t = ir.VectorType(v.type)
    return t.shape[0] * (VLEN // 64 if t.scalable else 1)


def _stores(module):
    """{(buffer, row, column): what stands there in the end}, each value as the ops and loaded elements it is made of; a push of the
    exp unit is taken by the pops behind it, oldest first."""
    func = module.body.operations[0].operation
    values = {a: [(a, k) for k in range(_vector(a))] for a in func.regions[0].blocks[0].arguments
              if isinstance(a.type, ir.VectorType)}
    memory, queue = {}, []

    def index(op, operands):
        if op.name.startswith("affine."):
            m = ir.AffineMapAttr(op.attributes["map"]).value
            return [ir.AffineConstantExpr(e).value for e in m.results]
        return [const_int(v) for v in list(operands)[:2]]

    for op in [o for o in walk(module.operation) if o.name not in ("builtin.module", "func.func", "func.return", "affine.for", "affine.yield")]:
        got, n = [values.get(v) for v in op.operands], _vector(op.results[0]) if len(op.results) and isinstance(
            op.results[0].type, ir.VectorType) else 0
        if op.name in split_groups.LOADS:
            row, at = index(op, list(op.operands)[1:])
            out = [memory.get((op.operands[0], row, at + k), ("in", op.operands[0], row, at + k)) for k in range(n)]
        elif op.name in split_groups.STORES:
            row, at = index(op, list(op.operands)[2:])
            memory.update({(op.operands[1], row, at + k): e for k, e in enumerate(got[0])})
            continue
        elif op.name == "arith.constant" or op.name == "llvm.mlir.poison":
            out = [str(op.attributes["value"]).split(":")[0] if op.name == "arith.constant" else None] * max(1, n)
        elif op.name == "vector.broadcast":
            out = [op.operands[0]] * n
        elif op.name == "vector.shuffle":
            out = [(got[0] + got[1])[k] if k >= 0 else None for k in ir.DenseI64ArrayAttr(op.attributes["mask"])]
        elif op.name == "arith.bitcast":        # the same bits
            out = got[0]
        elif op.name == "vector.bitcast" and n > len(got[0]):
            out = [half for word in got[0] for half in word or (None, None)]
        elif op.name == "vector.bitcast":
            out = [_Word(got[0][2 * k:2 * k + 2]) for k in range(n)]
        elif op.name == PACK:
            vl = const_int(op.operands[2])
            halves = [("arith.truncf", e) for e in got[0][:vl] + got[1][:vl]]
            out = [_Word(halves[2 * k:2 * k + 2]) for k in range(vl)] + [None] * (n - vl)
        elif op.name in (UNPACK_LO, UNPACK_HI):
            vl = const_int(op.operands[1])
            halves = [half for word in got[0][:vl] for half in word]
            halves = halves[vl:] if op.name == UNPACK_HI else halves[:vl]
            out = [("arith.extf", half) for half in halves] + [None] * (n - vl)
        elif op.name == "llvm.intr.vector.insert":
            into, part = (got if ir.VectorType(op.operands[0].type) == ir.VectorType(op.results[0].type) else got[::-1])
            at = ir.IntegerAttr(op.attributes["pos"]).value * (VLEN // 64 if ir.VectorType(op.operands[1].type).scalable else 1)
            out = into[:at] + part + into[at + len(part):]
        elif op.name == "llvm.intr.vector.extract":
            out = got[0][:n]
        elif op.name == "pytorchsim_tpu.eup.push":
            queue += [("exp", e) for e in got[0]]
            continue
        elif op.name == "pytorchsim_tpu.eup.pop":
            out, queue = queue[:n], queue[n:]
        else:
            at = lambda v, g, k: g[k] if isinstance(v.type, ir.VectorType) and g else v
            out = [(op.name, *(at(v, g, k) for v, g in zip(op.operands, got))) for k in range(max(1, n))]
        values[op.results[0]] = out
    return memory


def _split(module, core=CORE):
    """`module` after the pass, which stores what it did: {op name: the elements of each of its ops}."""
    assert module.operation.verify()
    before = _stores(module)
    split_groups.run(module, VLEN, core)
    assert module.operation.verify()
    assert before and _stores(module) == before, f"other values stored:\n{module}"
    widths = {}
    for op in walk(module.operation):
        of = [v for v in (*op.results, *op.operands) if isinstance(v.type, ir.VectorType)]
        if of:
            widths.setdefault(op.name, []).append(_vector(of[0]))
    return widths


def _copies(module):
    """The shuffles that move data."""
    return [o for o in walk(module.operation) if o.name == "vector.shuffle" and split_groups.PART not in o.attributes]


def an_op_takes_the_registers_its_unit_serves_in_a_cycle():
    """Breaks if a load of eight registers holds back what is behind it until its last register has issued, while the
    vector ALU stands empty."""
    m = _module(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<128xf32>
    %b = arith.addf %a, %two : vector<128xf32>
    %t = arith.truncf %b : vector<128xf32> to vector<128xbf16>
    %e = arith.extf %t : vector<128xbf16> to vector<128xf32>
    vector.transfer_write %e, %y[%c0, %c0] {{in_bounds = [true]}} : vector<128xf32>, {ROW}""")
    widths = _split(m)
    assert widths["affine.vector_load"] == [32] * 4 and widths["vector.transfer_write"] == [32] * 4, widths
    assert widths["arith.addf"] == widths["arith.truncf"] == widths["arith.extf"] == [64] * 2, widths
    assert not _copies(m), f"registers copied to join or part a group:\n{m}"


def a_load_and_a_store_take_no_more_ports_than_they_have_together():
    """Breaks if a scratchpad that serves four loads or four stores a cycle, but two of both, is given more than two at once."""
    m = _module(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<128xf32>
    affine.vector_store %a, %y[0, 0] : {ROW}, vector<128xf32>""")
    widths = _split(m, {"spad_ports": (4, 4, 2), "valu_slots": 4})
    assert widths["affine.vector_load"] == widths["affine.vector_store"] == [32] * 4, widths


def a_part_goes_on_where_the_one_before_it_ended():
    """Breaks if a part is loaded from its group's first element: at an index that is a value, and behind an affine one."""
    m = _module(f"""    affine.for %i = 0 to 1 {{
      %a = affine.vector_load %x[%i, 128] : {ROW}, vector<128xf32>
      affine.vector_store %a, %y[%i, 0] : {ROW}, vector<128xf32>
      %at = arith.addi %i, %c0 : index
      %b = vector.transfer_read %x[%i, %at], %pad {{in_bounds = [true]}} : {ROW}, vector<64xf32>
      vector.transfer_write %b, %y[%i, %at] {{in_bounds = [true]}} : vector<64xf32>, {ROW}
    }}""")
    split_groups.run(m, VLEN, CORE)
    assert m.operation.verify()
    ops = list(walk(m.operation))
    columns = [str(ir.AffineMapAttr(o.attributes["map"]).value.results[1]) for o in ops if o.name.startswith("affine.vector_")]
    assert columns == ["128", "160", "192", "224", "0", "32", "64", "96"], columns
    for name, first in ((o.name, 1 + (o.name == "vector.transfer_write")) for o in ops if o.name.startswith("vector.transfer_")):
        at = [producer(o.operands[first + 1]) for o in ops if o.name == name]
        assert len(at) == 2 and const_int(at[1].operands[1]) == 32 and at[1].operands[0] == at[0].results[0], m


def what_the_exp_unit_is_given_comes_back_in_its_order():
    """Breaks if the parts of two values pushed one behind the other are popped as one another's."""
    m = _module(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<128xf32>
    "pytorchsim_tpu.eup.push"(%a) : (vector<128xf32>) -> ()
    "pytorchsim_tpu.eup.push"(%two) : (vector<128xf32>) -> ()
    %p = "pytorchsim_tpu.eup.pop"() : () -> vector<128xf32>
    %q = "pytorchsim_tpu.eup.pop"() : () -> vector<128xf32>
    affine.vector_store %p, %y[0, 0] : {ROW}, vector<128xf32>
    affine.vector_store %q, %y[1, 0] : {ROW}, vector<128xf32>""")
    widths = _split(m)
    assert widths["pytorchsim_tpu.eup.push"] == widths["pytorchsim_tpu.eup.pop"] == [64] * 4, widths


def a_group_made_of_single_registers_is_read_in_parts():
    """Breaks if a part is taken for a copy of one register where the group's registers are not all the same, or where
    some of them come from the group the others were put into."""
    def group(registers, into):
        out = "    %none = llvm.mlir.poison : vector<[8]xf32>\n"
        for r in sorted(set(registers)):
            out += f"""    %l{r} = affine.vector_load %x[{r}, 0] : {ROW}, vector<16xf32>
    %z{r} = llvm.mlir.poison : vector<[2]xf32>
    %w{r} = llvm.intr.vector.insert %l{r}, %z{r}[0] : vector<16xf32> into vector<[2]xf32>
"""
        for k, r in enumerate(registers):
            out += f"    %g{k} = llvm.intr.vector.insert %w{r}, {into}[{2 * k}] : vector<[2]xf32> into vector<[8]xf32>\n"
            into = f"%g{k}"
        return out + f"""    %v = llvm.intr.vector.extract {into}[0] : vector<64xf32> from vector<[8]xf32>
    affine.vector_store %v, %y[0, 0] : {ROW}, vector<64xf32>"""

    for registers, into in (([0, 0, 0, 0], "%none"), ([0, 1, 2, 1], "%none"), ([0, 0], "%g")):
        assert _split(_module(group(registers, into)))["affine.vector_store"] == [32] * 2


def a_load_along_the_lanes_stays_whole():
    """Breaks if its second part is loaded further along the row instead of further down the lanes."""
    m = _module(f"""    %a = vector.transfer_read %x[%c0, %c0], %pad {{in_bounds = [false],
        permutation_map = affine_map<(d0, d1) -> (d0)>}} : {ROW}, vector<128xf32>
    affine.vector_store %a, %y[0, 0] : {ROW}, vector<128xf32>""")
    split_groups.run(m, VLEN, CORE)
    assert m.operation.verify()
    assert [_vector(o.results[0]) for o in walk(m.operation) if o.name == "vector.transfer_read"] == [128], m


def an_op_under_a_mask_takes_the_parts_joined():
    """Breaks if a value read under a mask is left in its parts, or the mask is split; or if the op a select under the
    mask takes its value from, which llc puts under the mask, is cut and the select left an instruction of its own. What
    the select takes where the mask does not hold, what something else reads too, a conversion, and what a scalar chooses are cut."""
    mul, two = "arith.mulf %a, %a : vector<128xf32>", "%m, %b, %two : vector<128xi1>, vector<128xf32>"
    narrow = "arith.truncf %a : vector<128xf32> to vector<128xbf16>"
    halves = "%m, %b, %h : vector<128xi1>, vector<128xbf16>"
    for op, select, also, parts in ((mul, two, "", [128]),
                                    (mul, "%m, %two, %b : vector<128xi1>, vector<128xf32>", "", [64] * 2),
                                    (mul, two, f"affine.vector_store %b, %y[1, 0] : {ROW}, vector<128xf32>", [64] * 2),
                                    (narrow, halves, "", [64] * 2)):
        m = _module(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<128xf32>
    %h = arith.constant dense<0.0> : vector<128xbf16>
    %b = {op}
    {also}
    %c = arith.select {select}
    {"%d = arith.extf %c : vector<128xbf16> to vector<128xf32>" if op == narrow else ""}
    affine.vector_store {"%d" if op == narrow else "%c"}, %y[0, 0] : {ROW}, vector<128xf32>""")
        widths = _split(m)
        assert widths[op.split()[0]] == parts and widths["arith.select"] == [128], (select, widths)
        assert not _copies(m), f"registers copied to join a group:\n{m}"
    m = _module(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<128xf32>
    %c = arith.select %m, %a, %two : vector<128xi1>, vector<128xf32>
    affine.vector_store %c, %y[0, 0] : {ROW}, vector<128xf32>""")
    assert _split(m)["affine.vector_load"] == [128]
    m = _module(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<128xf32>
    %b = arith.mulf %a, %a : vector<128xf32>
    %one = arith.cmpf olt, %s, %pad : f32
    %c = arith.select %one, %b, %two : vector<128xf32>
    affine.vector_store %c, %y[0, 0] : {ROW}, vector<128xf32>""")
    assert _split(m)["arith.mulf"] == [64] * 2


def a_value_the_same_in_every_part_is_made_once():
    """Breaks if a scalar's group, or a lane's value copied over one, is made again for each part."""
    m = _module(f"""    %one = affine.vector_load %x[0, 0] : {ROW}, vector<16xf32>
    %z = llvm.mlir.poison : vector<[2]xf32>
    %w = llvm.intr.vector.insert %one, %z[0] : vector<16xf32> into vector<[2]xf32>
    %g0 = llvm.mlir.poison : vector<[8]xf32>
    %g1 = llvm.intr.vector.insert %w, %g0[0] : vector<[2]xf32> into vector<[8]xf32>
    %g2 = llvm.intr.vector.insert %w, %g1[2] : vector<[2]xf32> into vector<[8]xf32>
    %g3 = llvm.intr.vector.insert %w, %g2[4] : vector<[2]xf32> into vector<[8]xf32>
    %g4 = llvm.intr.vector.insert %w, %g3[6] : vector<[2]xf32> into vector<[8]xf32>
    %lane = llvm.intr.vector.extract %g4[0] : vector<64xf32> from vector<[8]xf32>
    %wide = vector.shuffle %lane, %lane [{", ".join(str(k % 64) for k in range(128))}] : vector<64xf32>, vector<64xf32>
    %all = vector.broadcast %s : f32 to vector<128xf32>
    %a = affine.vector_load %x[1, 0] : {ROW}, vector<128xf32>
    %b = arith.mulf %a, %all : vector<128xf32>
    %c = arith.addf %b, %wide : vector<128xf32>
    affine.vector_store %c, %y[0, 0] : {ROW}, vector<128xf32>
    affine.vector_store %lane, %y[1, 0] : {ROW}, vector<64xf32>""")
    widths = _split(m)
    assert widths["vector.broadcast"].count(64) == 1, widths
    stored = [producer(o.operands[0]) for o in walk(m.operation) if o.name == "affine.vector_store"][-2:]
    assert stored[0].results[0] == stored[1].results[0], f"the lane's value made again for the second part:\n{m}"


def a_part_that_begins_inside_a_register_is_moved():
    """Breaks if the scheduler takes it for a name of registers, which is no instruction: 32 of the 64 bytes a register holds, made
    or read where 32 values of 64 bits are."""
    m = _module(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<64xf32>
    %l = arith.fptosi %a : vector<64xf32> to vector<64xi64>
    %b = arith.trunci %l : vector<64xi64> to vector<64xi8>
    %f = arith.sitofp %b : vector<64xi8> to vector<64xf32>
    affine.vector_store %f, %y[0, 0] : {ROW}, vector<64xf32>""")
    _split(m)
    assert [list(ir.DenseI64ArrayAttr(o.attributes["mask"])) for o in _copies(m)] == [list(range(64))], m
    m = _module(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<64xf32>
    %b = arith.fptosi %a : vector<64xf32> to vector<64xi8>
    %l = arith.extsi %b : vector<64xi8> to vector<64xi64>
    %f = arith.sitofp %l : vector<64xi64> to vector<64xf32>
    affine.vector_store %f, %y[0, 0] : {ROW}, vector<64xf32>""")
    _split(m)
    assert [list(ir.DenseI64ArrayAttr(o.attributes["mask"])) for o in _copies(m)] == [list(range(32, 64))], m


def a_block_inside_reads_the_parts_joined():
    """Breaks if an op of a loop's body reads a value that was cut in front of the loop."""
    m = _module(f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<128xf32>
    affine.for %i = 0 to 1 {{
      %b = arith.negf %a : vector<128xf32>
      affine.vector_store %b, %y[0, 0] : {ROW}, vector<128xf32>
    }}""")
    widths = _split(m)
    assert widths["affine.vector_load"] == [32] * 4 and widths["arith.negf"] == [64] * 2, widths


def a_machine_that_states_no_slots_keeps_its_groups():
    """Breaks if an op is cut for a core whose units are not said."""
    body = f"""    %a = affine.vector_load %x[0, 0] : {ROW}, vector<128xf32>
    %b = arith.addf %a, %two : vector<128xf32>
    affine.vector_store %b, %y[0, 0] : {ROW}, vector<128xf32>"""
    m = _module(body)
    before = str(m)
    split_groups.run(m, VLEN, {"spad_ports": None, "valu_slots": None})
    assert str(m) == before, m


CASES = [an_op_takes_the_registers_its_unit_serves_in_a_cycle,
         a_load_and_a_store_take_no_more_ports_than_they_have_together,
         a_part_goes_on_where_the_one_before_it_ended,
         what_the_exp_unit_is_given_comes_back_in_its_order,
         a_group_made_of_single_registers_is_read_in_parts,
         a_load_along_the_lanes_stays_whole,
         an_op_under_a_mask_takes_the_parts_joined,
         a_value_the_same_in_every_part_is_made_once,
         a_part_that_begins_inside_a_register_is_moved,
         a_block_inside_reads_the_parts_joined,
         a_machine_that_states_no_slots_keeps_its_groups]


def main():
    scheduler.load_units(scheduler.machine_units("pytorchsim_tpuv6e"))
    pytorchsim.register()
    failed = 0
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = False
        for case in CASES:
            try:
                case()
                print(f"PASS  {case.__name__}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:600]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
