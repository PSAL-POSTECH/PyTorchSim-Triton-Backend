"""A scratchpad buffer is a space-1 memref.alloc from bufferize to LLVM lowering, which nothing frees;
pytorchsim-materialize-scratchpad-buffers makes each a .spad global.
    python3 tests/passes/spad_alloc_lifetimes_cases.py        exit 0 iff every case holds"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.codegen import lower_file  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_independent import bufferize  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import walk  # noqa: E402

pytorchsim.register()
T = machine.subtarget()

_TWO = """module {
  func.func @f(%x: f32, %d: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %b = memref.alloc() : memref<8x4xf32, 1>
    %a = memref.alloc() : memref<4xf32, 1>
    %vx = vector.broadcast %x : f32 to vector<1xf32>
    vector.store %vx, %a[%c0] : memref<4xf32, 1>, vector<1xf32>
    vector.store %vx, %b[%c0, %c0] : memref<8x4xf32, 1>, vector<1xf32>
    %va = memref.load %a[%c0] : memref<4xf32, 1>
    %vb = memref.load %b[%c0, %c0] : memref<8x4xf32, 1>
    %s = arith.addf %va, %vb : f32
    memref.store %s, %d[%c0] : memref<4xf32>
    return
  }
}"""


def _ctx():
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    return ctx


def a_scratchpad_alloc_reaching_llvm_lowering_is_a_scratchpad_global_not_a_malloc():
    """Two allocs left to TO_LLVM: finalize-memref-to-llvm alone would make each a malloc on the heap.
    Each must instead be a global in .spad, and no malloc or free be declared."""
    with tempfile.TemporaryDirectory() as d:
        src, out = os.path.join(d, "in.mlir"), os.path.join(d, "out.mlir")
        with open(src, "w") as f:
            f.write(_TWO)
        lower_file(src, out, subtarget=T)
        with _ctx(), open(out) as f:
            m = ir.Module.parse(f.read())
            tops = [o.operation for o in m.body.operations]
            funcs = [ir.StringAttr(o.attributes["sym_name"]).value for o in tops if o.name == "llvm.func"]
            spad = [o for o in tops if o.name == "llvm.mlir.global" and "section" in o.attributes
                    and ir.StringAttr(o.attributes["section"]).value == ".spad"]
    assert not {"malloc", "free"} & set(funcs), funcs
    assert len(spad) == 2, [str(o) for o in tops]


def materialize_keeps_the_order_p04_once_gave_the_globals():
    """pytorchsim-bufferize moves each alloc ahead of the last, so the entry holds the last made first, and
    its globals were inserted at the module's top: the module order is the entry order, the first made
    spad0."""
    from pytorchsim_triton_compiler.pipeline.common import materialize_scratchpad_buffers as mat
    with _ctx(), ir.Location.unknown():
        m = ir.Module.parse(_TWO)
        mat.run(m, vectorlane=128)
        assert m.operation.verify()
        ops = list(walk(m.operation))
        globals_ = [(ir.StringAttr(o.attributes["sym_name"]).value,
                     str(ir.TypeAttr(o.attributes["type"]).value)) for o in ops if o.name == "memref.global"]
        named = [ir.FlatSymbolRefAttr(o.attributes["name"]).value for o in ops if o.name == "memref.get_global"]
        left = [o.name for o in ops if o.name == "memref.alloc"]
    assert globals_ == [("spad1", "memref<8x4xf32, 1>"), ("spad0", "memref<4xf32, 1>")], globals_
    assert named == ["spad1", "spad0"], named
    assert not left, left


def an_alloc_in_a_loop_stays_at_the_head_of_its_body():
    """Breaks if a buffer a trip makes is given the life of the whole function."""
    with _ctx(), ir.Location.unknown():
        m = ir.Module.parse("""module {
  func.func @f(%x: f32, %d: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      %a = memref.alloc() : memref<64xf32, 1>
      memref.store %x, %a[%i] : memref<64xf32, 1>
      %v = memref.load %a[%i] : memref<64xf32, 1>
      memref.store %v, %d[%i] : memref<64xf32>
    }
    return
  }
}""")
        bufferize.run(m)
        assert m.operation.verify()
        loop = [o for o in walk(m.operation) if o.name == "scf.for"][0]
        body = [o.operation for o in loop.regions[0].blocks[0].operations]
        allocs = [o for o in walk(m.operation) if o.name == "memref.alloc"]
        assert allocs == body[:1], [str(o) for o in body]
        assert ir.IntegerAttr(ir.MemRefType(allocs[0].results[0].type).memory_space).value == 1


def an_alloc_bufferize_did_not_make_from_a_tensor_is_refused_not_retyped():
    """The scratchpad's space comes from the tensors' encoding (one-shot-bufferize reads it); a buffer
    without it is refused, never given space 1 afterwards."""
    with _ctx(), ir.Location.unknown():
        m = ir.Module.parse("""module {
  func.func @f(%x: f32, %d: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %a = memref.alloc() : memref<64xf32>
    memref.store %x, %a[%c0] : memref<64xf32>
    %v = memref.load %a[%c0] : memref<64xf32>
    memref.store %v, %d[%c0] : memref<64xf32>
    return
  }
}""")
        try:
            bufferize.run(m)
        except bufferize._Fatal as e:
            assert "outside the scratchpad" in str(e), e
        else:
            raise AssertionError("taken")


def a_buffer_freed_under_an_if_is_refused_by_p04():
    """A buffer lives to the end of the block that allocates it, whichever way the program goes; one an op frees, here
    on one path only, is refused, never dropped."""
    with _ctx(), ir.Location.unknown():
        m = ir.Module.parse("""module {
  func.func @f(%x: f32, %c: i1, %d: memref<64xf32>) {
    %c0 = arith.constant 0 : index
    %a = memref.alloc() : memref<64xf32>
    memref.store %x, %a[%c0] : memref<64xf32>
    %v = memref.load %a[%c0] : memref<64xf32>
    memref.store %v, %d[%c0] : memref<64xf32>
    scf.if %c {
      memref.dealloc %a : memref<64xf32>
    }
    return
  }
}""")
        try:
            bufferize.run(m)
        except bufferize._Fatal as e:
            assert "free" in str(e), str(e)
            return
    raise AssertionError("a dealloc under scf.if passed pytorchsim-bufferize")


CASES = [a_scratchpad_alloc_reaching_llvm_lowering_is_a_scratchpad_global_not_a_malloc,
         materialize_keeps_the_order_p04_once_gave_the_globals,
         an_alloc_in_a_loop_stays_at_the_head_of_its_body,
         an_alloc_bufferize_did_not_make_from_a_tensor_is_refused_not_retyped,
         a_buffer_freed_under_an_if_is_refused_by_p04]


def main():
    bad = 0
    for case in CASES:
        try:
            case()
            print(f"ok    {case.__name__}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:300]}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
