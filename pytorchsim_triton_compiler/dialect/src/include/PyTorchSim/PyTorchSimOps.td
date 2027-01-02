#ifndef PYTORCHSIM_OPS
#define PYTORCHSIM_OPS

include "PyTorchSim/PyTorchSimDialect.td"
include "PyTorchSim/PyTorchSimTransferOps.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"

def PyTorchSim_TransferOp : PyTorchSim_TransferBase<PyTorchSim_Dialect, "transfer">;

def PyTorchSim_DotOp : PyTorchSim_Op<"dot", [DestinationStyleOpInterface, PyTorchSim_LayoutAnchor,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "One matrix product: init + a x b, batch axes leading.";
  let description = [{
    TritonGPU's tt.dot made this machine's own op where its layouts are decided: A, B and the
    init each carry the layout a matrix product's operands take, which no GPU dot encoding states. The
    init is the destination; on buffers the product is added into it. `indexing_maps`, as
    linalg.matmul's, names which axis of each operand is m, n and k once a layout has
    permuted its axes; absent, the matmul definition ([..,M,K] x [..,K,N] -> [..,M,N]).
    A buffer `a` whose M rows are runs of R a pitch apart has two axes for them, m floordiv R and m mod R.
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

def PyTorchSim_FusedDotOp : PyTorchSim_Op<"fused_dot", [DestinationStyleOpInterface, AttrSizedOperandSegments,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "A matrix product with the elementwise consumer of its result fused into it.";
  let description = [{
    A `pytorchsim.dot` of two axes whose consumer, a linalg.generic over the axes of the product, is computed on each
    element as the product yields it. `body` takes the element of the product, one of each of `ins` and of `outs`, and
    the element's index along each axis; it yields one element of each of `outs`. `consumer_maps` index `outs`, then
    `ins`, by the axes of `init`. An output whose map drops the last axis is a reduction along it: its block argument
    is the partial result, which starts from the identity of the combiner. No output's previous contents are read.
  }];
  let arguments = (ins AnyShaped:$a, AnyShaped:$b, AnyShaped:$init, Variadic<AnyShaped>:$outs,
                       Variadic<AnyShaped>:$ins, Optional<AnySignlessInteger>:$k_bound,
                       OptionalAttr<AffineMapArrayAttr>:$indexing_maps, AffineMapArrayAttr:$consumer_maps);
  let results = (outs Variadic<AnyRankedTensor>:$tensors);
  let regions = (region SizedRegion<1>:$body);
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return ::mlir::MutableOperandRange(getOperation(), 2, 1 + getOuts().size());
    }
  }];
}

def PyTorchSim_GatherOp : PyTorchSim_Op<"gather", [DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Each element of a tile taken from another along one axis, at the place an index tile names.";
  let description = [{
    Triton's tt.gather: `init[i] = src[i with i[axis] = index[i]]`, src, index and init one shape
    and, once laid out, one layout. `axis` is a stored axis once the layouts are made into shapes.
    Along the lane axis the cross-lane unit carries it (the index rows the pattern each lane reads
    by); along an axis inside each lane's bank, each lane's registers do. Where `index` is one row
    that every lane holds, entry i names the window of `src` along `axis` that window i of `init`
    takes; laid out, a lane holds its rows of window 0, then of window 1, and so on. Where `index`
    and `init` are one-dimensional and of one length, `src` may be of another: element i of each is
    on lane i mod the lanes. There `index` may also be a memref outside the scratchpad, the scalar
    instructions' copy of an argument, entry i the place of element i, of fewer entries than `init`
    where the last elements are of no use.
  }];
  let arguments = (ins AnyShaped:$src, AnyShaped:$index, AnyShaped:$init, I64Attr:$axis);
  let results = (outs Optional<AnyRankedTensor>:$result);
  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() { return getInitMutable(); }
  }];
}

def PyTorchSim_ScatterOp : PyTorchSim_Op<"scatter", [DestinationStyleOpInterface,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Each element or window of a tile put into another at the place an index tile names, in order.";
  let description = [{
    `init[index[i]] = src[i]` for i = 0, 1, ... in order, so the last of two equal indices is what
    stays; an index outside `init` writes nothing. All three are one-dimensional, `src` and `index`
    of one length, element i of each on lane i mod the lanes. Of a higher rank, `src` and `init`
    are as many windows of one shape, and `index`, one per window of `src` in every lane, picks the
    window; laid out, a lane holds its rows of window 0, then of window 1, and so on. No element from
    `count` on, where it is given, names a place. `matrix_rows` says that the tensor has two
    dimensions, those of size 1 aside, and each window is a row of it.
  }];
  let arguments = (ins AnyShaped:$src, AnyShaped:$index, AnyShaped:$init, OptionalAttr<I64Attr>:$count,
                       UnitAttr:$matrix_rows);
  let results = (outs Optional<AnyRankedTensor>:$result);
  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() { return getInitMutable(); }
  }];
}

def PyTorchSim_WaitOp : PyTorchSim_WaitBase<PyTorchSim_Dialect, "wait">;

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
    axis). A window of `src` (`static_*`), or of `dst` with `into_window`, whose rows hold
    `pad` in their other lanes, or what they held without one; `added_dims` broadcasts;
    neither: the same elements in row-major logical order. With `lane_shift` lane j of `src` is the
    machine's lane j + lane_shift, around.
  }];
  let arguments = (ins AnyType:$src, AnyType:$dst,
                       DenseI64ArrayAttr:$src_perm, DenseI64ArrayAttr:$dst_perm,
                       OptionalAttr<DenseI64ArrayAttr>:$static_offsets,
                       OptionalAttr<DenseI64ArrayAttr>:$static_sizes,
                       OptionalAttr<DenseI64ArrayAttr>:$static_strides,
                       UnitAttr:$into_window,
                       OptionalAttr<DenseI64ArrayAttr>:$added_dims, OptionalAttr<I64Attr>:$lane_shift,
                       Optional<AnyType>:$pad);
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

def PyTorchSim_PaddedViewOp : PyTorchSim_Op<"padded_view",
    [Pure, DeclareOpInterfaceMethods<ViewLikeOpInterface>]> {
  let summary = "Rows of buffers seen as a tile with zeros outside their bounds, which no buffer holds.";
  let description = [{
    The view's lanes are its `sources`' in turn, an equal share each. Element (l, i, j, ..) of `view` is element
    (l, start + i * s + j * t + ..) of the source lane l is of, by that source's of `starts` and the `strides` s, t, ..
    of the axes past the lanes', where each of those axes is within that source's `bounds` (low, high of each in turn,
    source after source), and zero elsewhere. A start may lie before its source's first row; no row within the bounds
    does. A dot reads it as its inputs, each row from where the source has it.
  }];
  let arguments = (ins Variadic<AnyMemRef>:$sources, DenseI64ArrayAttr:$starts, DenseI64ArrayAttr:$strides,
                       DenseI64ArrayAttr:$bounds);
  let results = (outs AnyMemRef:$view);
  let hasVerifier = 1;
}

def PyTorchSim_LaneIdOp : PyTorchSim_Op<"lane_id", [Pure]> {
  let summary = "The lane number, from the hardware and never from a loop: each element below `lanes`.";
  let arguments = (ins ConfinedAttr<I64Attr, [IntPositive]>:$lanes);
  let results = (outs VectorOfAnyRankOf<[AnySignlessIntegerOrIndex]>:$idx);
  let hasVerifier = 1;
}

def PyTorchSim_ProgramIdOp : PyTorchSim_Op<"program_id", [Pure]> {
  let summary = "This program's number along `axis` of the launch grid, Triton's tt.get_program_id.";
  let description = [{
    Below its axis's extent, which an i32 holds, and nothing more: the kernel object runs under
    any grid. The TOG and convert-to-llvm each make it, first thing, the function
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
