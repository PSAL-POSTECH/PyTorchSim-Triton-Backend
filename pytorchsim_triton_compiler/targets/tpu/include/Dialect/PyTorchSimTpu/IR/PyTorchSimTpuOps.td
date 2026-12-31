#ifndef PYTORCHSIM_TPU_OPS
#define PYTORCHSIM_TPU_OPS

include "PyTorchSim/PyTorchSimDialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"

// The tpu target's own ops: what its passes make (convert-pytorchsim-to-pytorchsim-tpu),
// written as VCIX by tpu-to-vcix. No common pass makes or reads one.
def PyTorchSimTpu_Dialect : Dialect {
  let name = "pytorchsim_tpu";
  let summary = "The tpu target's units' own ops.";
  let cppNamespace = "::pytorchsim::tpu";
}

// An op stated Pure is a function of its operands (tpu::Misc keeps no state, fp8.convert is the core's own). A unit op
// that states nothing moves its unit's state, which the unit's declaration describes (generic_sched/units).
class PyTorchSimTpu_Op<string mnemonic, list<Trait> traits = []>
    : Op<PyTorchSimTpu_Dialect, mnemonic, traits>;

def PyTorchSimTpu_PackedViewOp : PyTorchSimTpu_Op<"packed_view",
    [Pure, PyTorchSim_RetypedView, DeclareOpInterfaceMethods<ViewLikeOpInterface>]> {
  let summary = "A lane's bank read packed, as words of 32 bits, as many of its elements to a word as fit.";
  let arguments = (ins AnyMemRef:$bank);
  let results = (outs AnyMemRef:$words);
}

def PyTorchSimTpu_MiscLaneIdxOp : PyTorchSimTpu_Op<"misc.lane_idx", [Pure]> {
  let summary = "Each lane's own number, read from the Misc unit (vlane_idx), `vl` elements of it.";
  let arguments = (ins AnyTypeOf<[I32, I64]>:$vl);
  let results = (outs AnyVectorOfAnyRank:$idx);
}

def PyTorchSimTpu_MiscPackOp : PyTorchSimTpu_Op<"misc.pack", [Pure]> {
  let summary = "bf16 of `lo`'s f32 then `hi`'s, rounded to nearest even, two to a word (vpack).";
  let arguments = (ins AnyVectorOfAnyRank:$lo, AnyVectorOfAnyRank:$hi, Optional<AnyTypeOf<[I32, I64]>>:$vl);
  let results = (outs AnyVectorOfAnyRank:$words);
}

def PyTorchSimTpu_MiscPackInterleavedOp : PyTorchSimTpu_Op<"misc.pack_interleaved", [Pure]> {
  let summary = "Word w from f32 w of `high`, its upper half, and of `low`, each rounded to bf16, to nearest even (vpack.i): with a `low` of zeros, `high` rounded in place.";
  let arguments = (ins AnyVectorOfAnyRank:$high, AnyVectorOfAnyRank:$low, Optional<AnyTypeOf<[I32, I64]>>:$vl);
  let results = (outs AnyVectorOfAnyRank:$words);
}

def PyTorchSimTpu_MiscUnpackLoOp : PyTorchSimTpu_Op<"misc.unpack_lo", [Pure]> {
  let summary = "The first `vl` bf16 of `words`' 2 * vl, widened to f32.";
  let arguments = (ins AnyVectorOfAnyRank:$words, AnyTypeOf<[I32, I64]>:$vl);
  let results = (outs AnyVectorOfAnyRank:$wide);
}

def PyTorchSimTpu_MiscUnpackHiOp : PyTorchSimTpu_Op<"misc.unpack_hi", [Pure]> {
  let summary = "The last `vl` bf16 of `words`' 2 * vl, widened to f32.";
  let arguments = (ins AnyVectorOfAnyRank:$words, AnyTypeOf<[I32, I64]>:$vl);
  let results = (outs AnyVectorOfAnyRank:$wide);
}

def PyTorchSimTpu_MiscUnpackB11Op : PyTorchSimTpu_Op<"misc.unpack_b11", [Pure]> {
  let summary = "Each byte of `bytes` read as an E4M3B11FNUZ and widened to f32, element by element (vunpack.c.0.f8e4m3b11).";
  let arguments = (ins AnyVectorOfAnyRank:$bytes);
  let results = (outs AnyVectorOfAnyRank:$wide);
}

def PyTorchSimTpu_Fp8ConvertOp : PyTorchSimTpu_Op<"fp8.convert", [Pure]> {
  let summary = "Zvfofp8min's convert of `x`, element by element: 8-bit floats (as i8) to bf16 (vfwcvtbf16.f.f.v), bf16 to them (vfncvtbf16.f.f.w) or f32 to them (vfncvt.f.f.q); `e5m2` names E5M2 (vtype.altfmt), else E4M3.";
  let arguments = (ins AnyVectorOfAnyRank:$x, UnitAttr:$e5m2);
  let results = (outs AnyVectorOfAnyRank:$y);
}

def PyTorchSimTpu_MiscMinimumOp : PyTorchSimTpu_Op<"misc.minimum", [Pure]> {
  let summary = "The least of `lhs`' and `rhs`' f32 words, element by element over `vl`: a NaN if either is, -0 below +0 (vmin.f32).";
  let arguments = (ins AnyVectorOfAnyRank:$lhs, AnyVectorOfAnyRank:$rhs, AnyTypeOf<[I32, I64]>:$vl);
  let results = (outs AnyVectorOfAnyRank:$y);
}

def PyTorchSimTpu_MiscMaximumOp : PyTorchSimTpu_Op<"misc.maximum", [Pure]> {
  let summary = "The greatest of `lhs`' and `rhs`' f32 words, element by element over `vl`: a NaN if either is, +0 above -0 (vmax.f32).";
  let arguments = (ins AnyVectorOfAnyRank:$lhs, AnyVectorOfAnyRank:$rhs, AnyTypeOf<[I32, I64]>:$vl);
  let results = (outs AnyVectorOfAnyRank:$y);
}

// One elementwise function of the SFU each.
class PyTorchSimTpu_SfuOp<string fn> : PyTorchSimTpu_Op<"sfu." # fn> {
  let summary = "Elementwise " # fn # " in the SFU.";
  let arguments = (ins AnyVectorOfAnyRank:$x);
  let results = (outs AnyVectorOfAnyRank:$y);
}
def PyTorchSimTpu_SfuExpOp : PyTorchSimTpu_SfuOp<"exp">;
def PyTorchSimTpu_SfuErfOp : PyTorchSimTpu_SfuOp<"erf">;
def PyTorchSimTpu_SfuTanhOp : PyTorchSimTpu_SfuOp<"tanh">;
def PyTorchSimTpu_SfuSinOp : PyTorchSimTpu_SfuOp<"sin">;
def PyTorchSimTpu_SfuCosOp : PyTorchSimTpu_SfuOp<"cos">;
def PyTorchSimTpu_SfuLogOp : PyTorchSimTpu_SfuOp<"log">;
def PyTorchSimTpu_SfuAtanOp : PyTorchSimTpu_SfuOp<"atan">;

def PyTorchSimTpu_EupPushOp : PyTorchSimTpu_Op<"eup.push"> {
  let summary = "Pushes `x` into the EUP, which computes 2^x; eup.pop takes the oldest push's result.";
  let arguments = (ins AnyVectorOfAnyRank:$x);
}

def PyTorchSimTpu_EupPopOp : PyTorchSimTpu_Op<"eup.pop"> {
  let summary = "Takes the oldest eup.push's result.";
  let results = (outs AnyVectorOfAnyRank:$y);
}

def PyTorchSimTpu_MxuPrepOp : PyTorchSimTpu_Op<"mxu.prep"> {
  let summary = "Holds one half of a register pair in the MXU (vmatprep): weights', or an input's; of `array`, else 0.";
  let arguments = (ins AnyVectorOfAnyRank:$words, AnyTypeOf<[I32, I64]>:$vl, I64Attr:$format,
                       BoolAttr:$input, OptionalAttr<I64Attr>:$array);
}

def PyTorchSimTpu_MxuPushOp : PyTorchSimTpu_Op<"mxu.push"> {
  let summary = "Stages weights from the held half and `words` (vmatpush) into one half of the depth; of `array`, else 0.";
  let arguments = (ins AnyVectorOfAnyRank:$words, AnyTypeOf<[I32, I64]>:$vl, I64Attr:$format,
                       BoolAttr:$second_half, OptionalAttr<I64Attr>:$array);
}

def PyTorchSimTpu_MxuPrepMskOp : PyTorchSimTpu_Op<"mxu.prep.msk"> {
  let summary = "Holds the weights' half of a register pair as mxu.prep does, its rows at and past `live` zeros (vmatprep.subr.msk); of `array`, else 0.";
  let arguments = (ins AnyVectorOfAnyRank:$words, AnyTypeOf<[I32, I64]>:$vl, I64:$live, I64Attr:$format,
                       OptionalAttr<I64Attr>:$array);
}

def PyTorchSimTpu_MxuPushXposeOp : PyTorchSimTpu_Op<"mxu.push.xpose"> {
  let summary = "Stages transposed weights from the held half and `words` (vmatpush.xpose): a lane a depth, a register's rows columns, into one half of the columns; of `array`, else 0.";
  let arguments = (ins AnyVectorOfAnyRank:$words, AnyTypeOf<[I32, I64]>:$vl, I64Attr:$format,
                       BoolAttr:$second_half, OptionalAttr<I64Attr>:$array);
}

def PyTorchSimTpu_MxuMatmulOp : PyTorchSimTpu_Op<"mxu.matmul"> {
  let summary = "Streams one register of input rows (vmatmul) into `array`, else 0; `latch` first makes staged weights active.";
  let arguments = (ins AnyVectorOfAnyRank:$rows, AnyTypeOf<[I32, I64]>:$vl, I64Attr:$format, BoolAttr:$latch,
                       OptionalAttr<I64Attr>:$array);
}

def PyTorchSimTpu_MxuPopOp : PyTorchSimTpu_Op<"mxu.pop"> {
  let summary = "Takes one register of output rows (vpop) of `array`, else 0: the lower column half, or the upper; singles, or int32; with `add`, each row plus the next array's (vpop.add).";
  let arguments = (ins AnyTypeOf<[I32, I64]>:$vl, BoolAttr:$upper, I64Attr:$format, OptionalAttr<I64Attr>:$array,
                       UnitAttr:$add);
  let results = (outs AnyVectorOfAnyRank:$rows);
}

def PyTorchSimTpu_XluSetPatternOp : PyTorchSimTpu_Op<"xlu.set_pattern"> {
  let summary = "Sets the source lane of each lane for the permutes pushed after it (xlu_set_pattern).";
  let arguments = (ins AnyVectorOfAnyRank:$lanes, AnyTypeOf<[I32, I64]>:$vl);
}

def PyTorchSimTpu_XluPushOp : PyTorchSimTpu_Op<"xlu.push"> {
  let summary = "Pushes a register of words into the XLU `unit`, else 0; `mode` is permute, gather, transpose, broadcast or pattern (the lanes the next broadcast reads); `last` closes its tile.";
  let arguments = (ins AnyVectorOfAnyRank:$words, AnyTypeOf<[I32, I64]>:$vl, StrAttr:$mode,
                       OptionalAttr<I64Attr>:$unit, UnitAttr:$last);
}

def PyTorchSimTpu_XluPushReduceOp : PyTorchSimTpu_Op<"xlu.push_reduce"> {
  let summary = "Pushes a register the XLU combines across the lanes by `kind` (max, sum or min), on `unit`, else 0; `last` closes its tile.";
  let arguments = (ins AnyVectorOfAnyRank:$words, AnyTypeOf<[I32, I64]>:$vl, StrAttr:$kind,
                       OptionalAttr<I64Attr>:$unit, UnitAttr:$last);
}

def PyTorchSimTpu_XluPopOp : PyTorchSimTpu_Op<"xlu.pop"> {
  let summary = "Takes the oldest push's result of `unit`, else 0; `mode` is its push's (permute, gather, transpose, broadcast, reduce).";
  let arguments = (ins AnyTypeOf<[I32, I64]>:$vl, StrAttr:$mode, OptionalAttr<I64Attr>:$unit);
  let results = (outs AnyVectorOfAnyRank:$words);
}

#endif
