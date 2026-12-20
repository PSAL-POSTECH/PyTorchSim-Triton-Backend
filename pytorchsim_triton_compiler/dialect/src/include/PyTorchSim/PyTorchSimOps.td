#ifndef PYTORCHSIM_OPS
#define PYTORCHSIM_OPS

include "PyTorchSim/PyTorchSimDialect.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/InferIntRangeInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"

// Which way a transfer moves: DRAM into the scratchpad, or out to DRAM.
def PyTorchSim_Direction : I32EnumAttr<"Direction", "which way a transfer moves",
    [I32EnumAttrCase<"load", 0>, I32EnumAttrCase<"store", 1>]> {
  let cppNamespace = "::pytorchsim";
  let genSpecializedAttr = 0;
}
def PyTorchSim_DirectionAttr : EnumAttr<PyTorchSim_Dialect, PyTorchSim_Direction, "direction">;

def PyTorchSim_TransferOp : PyTorchSim_Op<"transfer",
    [DestinationStyleOpInterface, AttrSizedOperandSegments,
     DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "One DMA between DRAM and a scratchpad tile.";
  let description = [{
    `direction` is load (DRAM into the scratchpad) or store. The scratchpad side `sram` is
    the operand every axis reader relates; the DRAM side carries no layout, only `dram_strides`. A tensor tile and one result is the
    form above bufferization, a memref tile and no result the form below.
    Past the six fixed slots: the `gather_indices` (read at `offset_stride`), a
    [low, high] `bounds` per `bounded_dims` entry, a runtime `dyn_pad`, one
    `dyn_strides` value per `dyn_stride_axes` entry, a runtime offset stride.
    A `delinearize` states an axis's DRAM offset by a basis, outer to inner, each element a
    (radix, stride, modulus, phase) record: the outermost radix 0 is the rest
    of the axis, a modulus 0 an affine element, and the axis's `dram_strides` entry is
    its inner element's. A `subview` moves only that rectangle of the tile,
    `dram_offset` addressing its first element; a `delinearize` is what
    legalize-transfers turns into such chunks, so the two never meet.
    A chunk bounded on an axis its subview covers is a pad chunk: the bounds are
    static and miss the subview, so every element of the subview takes the pad.
  }];
  let arguments = (ins AnyMemRef:$dram, Index:$dram_offset,
                       AnyType:$sram, Index:$sram_offset,
                       Index:$semaphore,
                       Optional<AnyShaped>:$gather_indices,
                       Variadic<Index>:$bounds,
                       Optional<I64>:$dyn_pad,
                       Variadic<I64>:$dyn_strides,
                       Optional<I64>:$dyn_offset_stride,
                       PyTorchSim_DirectionAttr:$direction,
                       I64Attr:$dram_arg,
                       I64ArrayAttr:$dram_strides,
                       OptionalAttr<I64ArrayAttr>:$bounded_dims,
                       OptionalAttr<I64Attr>:$pad,
                       OptionalAttr<I64ArrayAttr>:$dyn_stride_axes,
                       OptionalAttr<I64Attr>:$offset_stride,
                       OptionalAttr<I64Attr>:$gather_dim,
                       OptionalAttr<I64ArrayAttr>:$chunk_sizes,
                       OptionalAttr<TypedArrayAttrBase<DenseI64ArrayAttr,
                           "one basis per tile axis, empty where it is not delinearized">>:$delinearize,
                       OptionalAttr<TypedArrayAttrBase<DenseI64ArrayAttr,
                           "one [lo, hi] per tile axis, empty where the whole axis moves">>:$subview,
                       UnitAttr:$dram_bound,
                       OptionalAttr<BoolAttr>:$async);
  let results = (outs Optional<AnyType>:$tile);
  let hasVerifier = 1;
  let extraClassDeclaration = [{

    ::mlir::MutableOperandRange getDpsInitsMutable();
  }];
}

def PyTorchSim_DotOp : PyTorchSim_Op<"dot", [DestinationStyleOpInterface, PyTorchSim_LayoutAnchor,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "One matrix product: init + a x b, batch axes leading.";
  let description = [{
    TritonGPU's tt.dot made this machine's own op where its layouts are decided: A, B and the
    init each carry the layout a matrix product's operands take, which no GPU dot encoding states. The
    init is the destination; on buffers the product is added into it. `indexing_maps`, as
    linalg.matmul's, names which axis of each operand is m, n and k once a layout has
    permuted its axes; absent, the matmul definition ([..,M,K] x [..,K,N] -> [..,M,N]).
    `k_bound`, when given, is a run-time count of b's K rows: the rows at and past it are
    taken as zeros (b's own data there is never read into the product), as a select of b by
    k < bound would make them.
  }];
  let arguments = (ins AnyShaped:$a, AnyShaped:$b, AnyShaped:$init, Optional<AnySignlessInteger>:$k_bound,
                       OptionalAttr<AffineMapArrayAttr>:$indexing_maps);
  let results = (outs Optional<AnyRankedTensor>:$result);
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() { return getInitMutable(); }
  }];
}

def PyTorchSim_GatherOp : PyTorchSim_Op<"gather", [DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Each element of a tile taken from another along one axis, at the place an index tile names.";
  let description = [{
    Triton's tt.gather: `init[i] = src[i with i[axis] = index[i]]`, src, index and init one shape
    and, once laid out, one layout. `axis` is a stored axis once the layouts are made into shapes.
    Along the lane axis the cross-lane unit carries it (the index rows the pattern each lane reads
    by); along an axis inside each lane's bank, each lane's registers do.
  }];
  let arguments = (ins AnyShaped:$src, AnyShaped:$index, AnyShaped:$init, I64Attr:$axis);
  let results = (outs Optional<AnyRankedTensor>:$result);
  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() { return getInitMutable(); }
  }];
}

def PyTorchSim_WaitOp : PyTorchSim_Op<"wait", [PyTorchSim_WaitEffects]> {
  let summary = "Block until every transfer signalled on `semaphore` since its last wait has landed.";
  let description = [{
    A transfer signals `semaphore` with the elements it moves; one wait covers every transfer signalled
    on `semaphore` since its previous wait, in any completion order, and `amount` is their sum.
    `in_flight_buffers` names the scratchpad buffers those transfers move into or out of: what the wait reads
    and writes of them is the transfers in flight there (InFlight), not one element of their
    data; it is where their lives must still reach.
  }];
  let arguments = (ins Index:$semaphore, Index:$amount,
                       Arg<Variadic<AnyMemRef>, "",
                           [MemRead<PyTorchSim_InFlight>, MemWrite<PyTorchSim_InFlight>]>:$in_flight_buffers);
  let hasVerifier = 1;
}

def PyTorchSim_DistributedReductionOp : PyTorchSim_Op<"distributed_reduction"> {
  let summary = "A reduction across the distributed axis: every element of a column combined into one row.";
  let description = [{
    `src` is spread over the distributed axis (axis 0 of its bank shape); `dst` is one row every
    lane holds (UNIFORM). Column by column, the elements of `src` along the distributed axis are
    combined by the region and the result combined with what `dst` held. The region's block takes
    the accumulated element and the next element and ends in pytorchsim.yield of the combined one.
    Which unit does it is the target's (its LOWER_PASSES). Buffers only:
    vectorize makes it from a linalg.reduce over the distributed axis once every buffer is placed. A
    reduction that stays within each element's holder is pytorchsim.reduction.
  }];
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$src, Arg<AnyMemRef, "", [MemRead, MemWrite]>:$dst);
  let regions = (region SizedRegion<1>:$combiner);
  let hasVerifier = 1;
}

def PyTorchSim_ConvertLayoutOp : PyTorchSim_Op<"convert_layout", [DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "A tile carried into another layout; which unit carries it is the target's choice.";
  let description = [{
    What moves, never how, in LOGICAL axes (`*_perm`: the logical axis of each stored
    axis). A window of `src` (`static_*`), or of `dst` with `into_window`; `added_dims`
    broadcasts; neither: the same elements in row-major logical order.
  }];
  let arguments = (ins AnyType:$src, AnyType:$dst,
                       DenseI64ArrayAttr:$src_perm, DenseI64ArrayAttr:$dst_perm,
                       OptionalAttr<DenseI64ArrayAttr>:$static_offsets,
                       OptionalAttr<DenseI64ArrayAttr>:$static_sizes,
                       OptionalAttr<DenseI64ArrayAttr>:$static_strides,
                       UnitAttr:$into_window,
                       OptionalAttr<DenseI64ArrayAttr>:$added_dims);
  let results = (outs Optional<AnyType>:$converted);
  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return ::mlir::MutableOperandRange(getDstMutable());
    }
  }];
}

def PyTorchSim_BankViewOp : PyTorchSim_Op<"bank_view",
    [Pure, PyTorchSim_BankView, DeclareOpInterfaceMethods<ViewLikeOpInterface>]> {
  let summary = "A buffer seen with the strides one lane's bank of the scratchpad really has.";
  let arguments = (ins AnyMemRef:$source);
  let results = (outs AnyMemRef:$view);
}

def PyTorchSim_LaneIdOp : PyTorchSim_Op<"lane_id", [Pure, PyTorchSim_LaneVariant,
    DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let summary = "The lane number, from the hardware and never from a loop: each element below `lanes`.";
  let arguments = (ins ConfinedAttr<I64Attr, [IntPositive]>:$lanes);
  let results = (outs VectorOfAnyRankOf<[AnySignlessIntegerOrIndex]>:$idx);
  let hasVerifier = 1;
}

def PyTorchSim_ProgramIdOp : PyTorchSim_Op<"program_id", [Pure,
    DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let summary = "This program's number along `axis` of the launch grid, Triton's tt.get_program_id.";
  let description = [{
    Below its axis's extent, which an i32 holds, and nothing more: the kernel object runs under
    any grid. The TOG and convert-pytorchsim-to-llvm each make it, first thing, the function
    argument kernel_object.TRAILING_GRID_PARAMS names for the axis (liveness.lower_program_ids).
  }];
  let arguments = (ins ConfinedAttr<I32Attr, [IntNonNegative, IntMaxValue<2>]>:$axis);
  let results = (outs I32:$id);
}

def PyTorchSim_StridedLoadOp : PyTorchSim_Op<"strided_load"> {
  let summary = "One vector of `count` elements `stride` apart from `indices`.";
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$base, Variadic<Index>:$indices,
                       I64Attr:$stride, I64Attr:$count);
  let results = (outs AnyVectorOfAnyRank:$result);
}

def PyTorchSim_StridedStoreOp : PyTorchSim_Op<"strided_store"> {
  let summary = "One vector into `count` elements `stride` apart from `indices`.";
  let arguments = (ins AnyVectorOfAnyRank:$value, Arg<AnyMemRef, "", [MemWrite]>:$base,
                       Variadic<Index>:$indices, I64Attr:$stride, I64Attr:$count);
}

def PyTorchSim_ReductionOp : PyTorchSim_Op<"reduction", [Pure, SameVariadicOperandSize]> {
  let summary = "Vectors folded to one element each, then combined with `accs`: a vector.reduction "
                "with an accumulator whose combiner is the body, its ins the fold and outs the accs.";
  let arguments = (ins Variadic<AnyVectorOfAnyRank>:$vectors, Variadic<AnyVectorOfAnyRank>:$accs);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$combiner);
}

def PyTorchSim_YieldOp : PyTorchSim_Op<"yield", [Pure, Terminator]> {
  let summary = "What a reduction's combiner hands back.";
  let arguments = (ins Variadic<AnyType>:$values);
}

def PyTorchSim_FusionFenceOp : PyTorchSim_Op<"fusion_fence",
                                         [Pure, SameOperandsAndResultType]> {
  let summary = "A value handed straight back, so nothing fuses across it.";
  let description = [{
    The fuse-elementwise-ops pass's own marker: it makes and erases it, and it never leaves that pass.
  }];
  let arguments = (ins AnyType:$source);
  let results = (outs AnyType:$fenced);
}

class PyTorchSim_RuntimeAttributeOp<string mnemonic, list<Trait> traits = []>
    : PyTorchSim_Op<"runtime_attribute." # mnemonic, traits> {
  let hasVerifier = 1;
}

def PyTorchSim_RuntimeAttributeScalarOp : PyTorchSim_RuntimeAttributeOp<"scalar",
    [MemoryEffects<[MemWrite<PyTorchSim_RuntimeAttribute>]>, AllTypesMatch<["value", "result"]>]> {
  let summary = "A value the program reads from data and its TOG must know, recorded outside every loop.";
  let description = [{
    Records `value` as record `id` (of rank 0), read outside every loop, and yields it.
  }];
  let arguments = (ins AnySignlessIntegerOrIndex:$value, I32Attr:$id, I32Attr:$rank);
  let results = (outs AnySignlessIntegerOrIndex:$result);
}

def PyTorchSim_RuntimeAttributeArrayOp : PyTorchSim_RuntimeAttributeOp<"array",
    [MemoryEffects<[MemWrite<PyTorchSim_RuntimeAttribute>]>]> {
  let summary = "An array of values the program reads from data, recorded before the loop nest that reads them.";
  let description = [{
    Records, as record `id` (of `rank` dims), the elements `source[base + sum(t_d * strides_d)]`
    for every trip `t` below `extents`, each dim of the record bounded by `capacity`.
  }];
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$source, Index:$base, Variadic<Index>:$extents,
                       I32Attr:$id, I32Attr:$rank, DenseI64ArrayAttr:$strides, DenseI64ArrayAttr:$capacity);
}

def PyTorchSim_RuntimeAttributeElementOp : PyTorchSim_RuntimeAttributeOp<"element",
    [MemoryEffects<[MemRead<PyTorchSim_RuntimeAttribute>]>, AllTypesMatch<["value", "result"]>]> {
  let summary = "An element of an array record, where the loop reads it.";
  let description = [{
    Yields `value`, element `indices` (trips) of record `id`, an array record.
  }];
  let arguments = (ins AnySignlessIntegerOrIndex:$value, Variadic<Index>:$indices, I32Attr:$id, I32Attr:$rank);
  let results = (outs AnySignlessIntegerOrIndex:$result);
}

def PyTorchSim_RuntimeAttributeIndexOp : PyTorchSim_RuntimeAttributeOp<"index",
    [MemoryEffects<[MemWrite<PyTorchSim_RuntimeAttribute>]>, SameVariadicOperandSize]> {
  let summary = "An index tile the program reads from data, recorded at each trip before the indirect transfer it addresses.";
  let description = [{
    Records the index tile `source` as record `id` (of `rank` dims) at trip `indices` of the
    `extents` leading trips, just before the indirect transfer it addresses; each dim of the
    record is bounded by `capacity`.
  }];
  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$source, Variadic<Index>:$indices, Variadic<Index>:$extents,
                       I32Attr:$id, I32Attr:$rank, DenseI64ArrayAttr:$capacity);
}

// The math functions a machine provides, one op each: the standard function of the same name on a float
// scalar, vector or tensor, whose target lowers it (exp is e^x; minimum and maximum give NaN if either is NaN).
def PyTorchSim_FloatLike : AnyTypeOf<[AnyFloat, VectorOfAnyRankOf<[AnyFloat]>, TensorOf<[AnyFloat]>]>;

class PyTorchSim_MathUnaryOp<string fn> : PyTorchSim_Op<"math." # fn, [Pure, SameOperandsAndResultType, ElementwiseMappable]> {
  let summary = "Elementwise " # fn # ", as the standard math function.";
  let arguments = (ins PyTorchSim_FloatLike:$x);
  let results = (outs PyTorchSim_FloatLike:$result);
}
def PyTorchSim_MathExpOp : PyTorchSim_MathUnaryOp<"exp">;
def PyTorchSim_MathErfOp : PyTorchSim_MathUnaryOp<"erf">;
def PyTorchSim_MathTanhOp : PyTorchSim_MathUnaryOp<"tanh">;
def PyTorchSim_MathSinOp : PyTorchSim_MathUnaryOp<"sin">;
def PyTorchSim_MathCosOp : PyTorchSim_MathUnaryOp<"cos">;
def PyTorchSim_MathLogOp : PyTorchSim_MathUnaryOp<"log">;
def PyTorchSim_MathAtanOp : PyTorchSim_MathUnaryOp<"atan">;

class PyTorchSim_MathBinaryOp<string fn> : PyTorchSim_Op<"math." # fn, [Pure, SameOperandsAndResultType, ElementwiseMappable]> {
  let summary = "Elementwise " # fn # ", as arith." # fn # "f: NaN if either operand is NaN.";
  let arguments = (ins PyTorchSim_FloatLike:$lhs, PyTorchSim_FloatLike:$rhs);
  let results = (outs PyTorchSim_FloatLike:$result);
}
def PyTorchSim_MathMinimumOp : PyTorchSim_MathBinaryOp<"minimum">;
def PyTorchSim_MathMaximumOp : PyTorchSim_MathBinaryOp<"maximum">;

#endif
