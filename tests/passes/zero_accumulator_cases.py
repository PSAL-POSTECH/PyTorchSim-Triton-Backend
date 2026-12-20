"""A dot whose accumulator holds zero writes its first K subtile's pops and drops the zero fill; one loaded
or filled non-zero keeps its fill and adds every pop.
    python3 tests/passes/zero_accumulator_cases.py   exit 0 iff all hold"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.pytorchsim_tpu import MxuPopOp  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_dot  # noqa: E402
from pytorchsim_triton_compiler.support.passes import dump_name  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

CASES_DIR = os.path.join(ROOT, "tests", "cases")
STAGING = os.path.join(CASES_DIR, "mechanism", "tile", "tile_gemm_epilogue_shared_staging.py")
LOADED = os.path.join(CASES_DIR, "mechanism", "tile", "tile_gemm_streamed_accumulator.py")
K_LOOP = os.path.join(CASES_DIR, "smoke", "gemm.py")
# Flash attention: QK^T's C is filled zero in the loop over key blocks.
KEY_LOOP = os.path.join(CASES_DIR, "workloads", "attention.py")


def _transformed(kernel, d):
    """The IR tpu-lower-dot starts from, parsed: the last pass dump of the target's layer below its dump; the
    kernel's expect_ir verdict is not what is read."""
    env = dict(os.environ, PYTORCHSIM_COMPILE_DUMP_PASSES="1")
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"), kernel,
                    "--workdir", d, "--to", "target-specific"], check=False, capture_output=True, env=env)
    folder = os.path.join(d, "passes", "3-target-specific")
    dumps = sorted(os.listdir(folder))
    at = next(i for i, n in enumerate(dumps) if n.endswith(f"-{dump_name(lower_dot)}.mlir"))
    return ir.Module.parse(open(os.path.join(folder, dumps[at - 1])).read())


def _root(v):
    while True:
        o = getattr(v, "owner", None)
        o = getattr(o, "operation", o)
        if not isinstance(o, ir.Operation):
            return v
        if o.name == "memref.get_global":
            return ir.FlatSymbolRefAttr(o.attributes["name"]).value
        if not len(o.operands):
            return v
        v = o.operands[0]


def _lower(m):
    """(accumulator roots, every loop store into one of them after the matmul lowering) for module `m`."""
    roots = {_root(o.operands[2]) for o in walk(m.operation) if o.name == "pytorchsim.dot"}
    assert roots, "no dot"
    lower_dot.run(m, subtarget=machine.subtarget())
    assert m.operation.verify()
    inits = [o for o in walk(m.operation)
             if o.name == "affine.vector_store" and _root(o.operands[1]) in roots]
    return roots, inits


def _popped(v):
    """The pop whose bitcast `v` is, or None."""
    o = getattr(v, "owner", None)
    o = getattr(o, "operation", o)
    if not isinstance(o, ir.Operation) or o.name != "arith.bitcast":
        return None
    p = getattr(o.operands[0].owner, "operation", o.operands[0].owner)
    return p if isinstance(p, ir.Operation) and p.name == MxuPopOp.OPERATION_NAME else None


def _pops(m):
    """(pops written to C as popped, pops added into C, pops) -- by the users of each pop's value; on two
    arrays, a pop and the next array's, summed as they come, count once by the users of their sum."""
    written = added = taken = 0
    for o in walk(m.operation):
        if o.name != MxuPopOp.OPERATION_NAME:
            continue
        users = [u.owner for u in o.results[0].uses]
        assert len(users) == 1 and users[0].name == "arith.bitcast", users
        v = users[0].results[0]
        sums = [u.owner for u in v.uses
                if u.owner.name == "arith.addf" and all(_popped(x) for x in u.owner.operands)]
        if sums:
            if _popped(sums[0].operands[0]) != o:
                continue
            v = sums[0].results[0]
        taken += 1
        names = [u.owner.name for u in v.uses]
        written += names.count("vector.transfer_write")
        added += names.count("arith.addf")
    return written, added, taken


def a_zero_accumulator_loses_its_fill_and_copy():
    with tempfile.TemporaryDirectory() as d, ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = _transformed(STAGING, d)
        _, inits = _lower(m)
        assert not inits, f"{len(inits)} loop store(s) still fill or copy into an accumulator"


def the_first_k_pops_do_not_read_c():
    with tempfile.TemporaryDirectory() as d, ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = _transformed(STAGING, d)
        _lower(m)
        written, added, taken = _pops(m)
        assert added < taken, (written, added, taken)


def _keeps_read_add_write(m, inits_left):
    roots, inits = _lower(m)
    written, added, _ = _pops(m)
    assert written == 0 and added, (written, added)
    assert bool(inits) == inits_left, inits


def a_loaded_accumulator_adds_every_pop():
    with tempfile.TemporaryDirectory() as d, ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        _keeps_read_add_write(_transformed(LOADED, d), False)


def a_k_loop_s_first_trip_writes_its_pops_and_the_fill_goes():
    """K = 2 * BK: the loop's two trips come out of it (lower_dot's _peel_k_loops), the first a
    dot whose C its fill proves zero, so its pops are written and the fill goes; the second's pops
    are added. (A loop that carries its C kept its fill and added every pop before the peel.)"""
    with tempfile.TemporaryDirectory() as d, ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = _transformed(K_LOOP, d)
        _, inits = _lower(m)
        written, added, _ = _pops(m)
        assert written and added, (written, added)
        assert not inits, f"{len(inits)} loop store(s) still fill the accumulator"


def a_non_zero_fill_is_kept_and_added_to():
    with tempfile.TemporaryDirectory() as d, ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = _transformed(STAGING, d)
        fills = [o for o in walk(m.operation) if o.name == "affine.vector_store"
                 and o.operands[0].owner.name == "arith.constant"]
        assert fills, fills
        for fill in fills:                   # each dot's own
            fill.operands[0] = _splat(fill.operands[0], 1.0)
        _keeps_read_add_write(m, True)


def _zero_fill_in_loop(m):
    """The store of zero into QK^T's C in the loop over key blocks."""
    dot = next(o for o in walk(m.operation) if o.name == "pytorchsim.dot")
    assert dot.parent.name == "scf.for", dot.parent.name
    C = _root(dot.operands[2])
    fills = [o for o in walk(dot.parent) if o.name == "affine.vector_store"
             and _root(o.operands[1]) == C and o.operands[0].owner.name == "arith.constant"]
    assert len(fills) == 1, fills
    return fills[0]


def _splat(like, value):
    """A splat constant of `like`'s vector type, `value` its element, before `like`'s op."""
    ty = like.type
    attr = ir.DenseElementsAttr.get_splat(ty, ir.FloatAttr.get(ir.VectorType(ty).element_type, value))
    with ir.InsertionPoint(like.owner):
        return ir.Operation.create("arith.constant", results=[ty], attributes={"value": attr}).results[0]


def _pop_users(m):
    """The op each pop's value goes to, past its bitcast, one name a pop."""
    names = []
    for o in walk(m.operation):
        if o.name == MxuPopOp.OPERATION_NAME:
            cast = next(u.owner for u in o.results[0].uses)
            names += [u.owner.name for u in cast.results[0].uses]
    return names


def a_key_loop_s_zero_fill_of_c_is_not_added_to():
    """The zero tile is filled in the loop over key blocks, before the dot: no copy brings it in,
    so QK^T's pops (the first half of the pops) are not added into C -- they go to its walk, which runs at
    them -- and only PV's (the second half) are."""
    with tempfile.TemporaryDirectory() as d, ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = _transformed(KEY_LOOP, d)
        _zero_fill_in_loop(m)
        _lower(m)
        names = _pop_users(m)
        half = len(names) // 2
        assert half and len(names) == 2 * half, names
        assert "arith.addf" not in names[:half] and set(names[half:]) == {"arith.addf"}, names


def a_key_loop_s_non_zero_fill_of_c_adds_every_pop():
    with tempfile.TemporaryDirectory() as d, ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = True
        m = _transformed(KEY_LOOP, d)
        fill = _zero_fill_in_loop(m)
        fill.operands[0] = _splat(fill.operands[0], 1.0)
        _lower(m)
        written, added, _ = _pops(m)
        assert written == 0 and added, (written, added)


CASES = [a_zero_accumulator_loses_its_fill_and_copy,
         the_first_k_pops_do_not_read_c,
         a_loaded_accumulator_adds_every_pop,
         a_k_loop_s_first_trip_writes_its_pops_and_the_fill_goes,
         a_non_zero_fill_is_kept_and_added_to,
         a_key_loop_s_zero_fill_of_c_is_not_added_to,
         a_key_loop_s_non_zero_fill_of_c_adds_every_pop]


def main():
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {e!r}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
