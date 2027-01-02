//===----------------------------------------------------------------------===//
//
// Copyright (c) Meta Platforms, Inc. and affiliates, Microsoft Corporation.
// Licensed under the MIT license.
//
//===----------------------------------------------------------------------===//

#include <numeric>
#include "PyTorchSimExt/AnalysisStructured/PtrAnalysis.h"

#include "llvm/ADT/ScopeExit.h"
#include "PyTorchSimExt/Utils/Encoding.h"
#include "PyTorchSimExt/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "PyTorchSimExt/Analysis/MaskAnalysis.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "PyTorchSimExt/Analysis/OpFoldResultUtils.h"

#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/DialectConversion.h"
#include "PyTorchSimExt/Dialect/TritonStructured/IR/TritonStructuredDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "PyTorchSim/PyTorchSimOps.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"
#include <cassert>
#include <cstddef>
#include <optional>
#include <queue>
#include <string>

#define DEBUG_TYPE "triton-ptr-analysis"

using namespace mlir;

// Try to apply unstructured mask on the ptr.
// A wrapped make_tptr is refused: the gather op has no `shape` field. The
// division below is safe because a base offset never sits on a stride-0 axis.
// A MASK ON AN AXIS OF ONE POSITION IS A SCALAR PREDICATE. It cannot vary along
// an axis that has nowhere to vary -- `um[:, None]` broadcast over a row gives
// every element the same bool -- so it is that axis's EXTENT, 1 or 0, and needs
// neither a gather nor a per-element slot. Runs BEFORE either, or the cheapest
// answer is the one nobody reaches.
static void foldScalarPredicate(triton::MaskState &mstate, Location loc,
                                OpBuilder &builder) {
  auto masks = mstate.getUnstructuredMasks();
  if (masks.size() != 1) {
    return;
  }
  auto [dim, mask] = masks[0];
  auto one = getConstantIntValue(mstate.dims[dim]);
  if (!one || *one != 1) {
    return;
  }
  auto maskTy = dyn_cast<RankedTensorType>(mask.getType());
  if (!maskTy || maskTy.getNumElements() != 1) {
    return;
  }
  SmallVector<Value> zeros(
      maskTy.getRank(),
      arith::ConstantIndexOp::create(builder, loc, 0).getResult());
  Value pred =
      tensor::ExtractOp::create(builder, loc, mask, zeros).getResult();
  Value kept = arith::ConstantIndexOp::create(builder, loc, 1).getResult();
  Value gone = arith::ConstantIndexOp::create(builder, loc, 0).getResult();
  mstate.dims[dim] =
      arith::SelectOp::create(builder, loc, pred, kept, gone).getResult();
  mstate.masks[dim] = nullptr;
}

// `index` HAS NO WIDTH IN THE TYPE SYSTEM and 64 is the only one it has here;
// getIntOrFloatBitWidth() aborts rather than say so.
static unsigned intWidthOf(Type t) {
  if (auto shaped = dyn_cast<ShapedType>(t))
    t = shaped.getElementType();
  return isa<IndexType>(t) ? 64u : t.getIntOrFloatBitWidth();
}

// DOES THIS CAST CARRY THE VALUE THROUGH UNCHANGED? Only a sign extension
// does: an unsigned one adds 2^N to a negative input and a truncation drops
// however many 2^N it must. `std::nullopt` when the op is not a width change.
//
// ASKED BY DIRECTION, NOT BY NAME, because `arith.index_cast` is both -- it
// widens an i32 to `index` and NARROWS an `index` to i32, and the corpus has
// the second (addptr_scalar_for.mlir and three more).
static std::optional<bool> widthChangeKeepsValue(Operation *def) {
  if (!isa<arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp,
           arith::IndexCastUIOp, arith::TruncIOp>(def))
    return std::nullopt;
  bool widens = intWidthOf(def->getResult(0).getType()) >=
                intWidthOf(def->getOperand(0).getType());
  return widens && isa<arith::ExtSIOp, arith::IndexCastOp>(def);
}

static Value rebuildGatherWithMask(Operation *op, Value ptr,
                                   triton::MaskState &mstate, Location loc,
                                   OpBuilder builder) {
  // WILL THE POINTER TAKE THIS MASK? It will when the pointer is already a
  // gather and the mask is on the gathered axis -- that mask says which rows
  // participate, which is what a partial gather is. Then it rebuilds the op
  // with the mask in the slot upstream gave it, dropping nothing: a gather
  // pointer has no shape or order to drop and the rung does not change.
  // A null RESULT IS NOT A FAILURE, it is "the pointer cannot say this" --
  // both callers then put the mask on the access instead.
  SmallVector<std::pair<unsigned, Value>> masks = mstate.getUnstructuredMasks();
  if (masks.empty()) {
    return ptr;
  }
  if (masks.size() > 1) {
    LLVM_DEBUG(op->emitRemark(
        "MaskAnalysis failed for more than one unstructured masks"));
    return nullptr;
  }

  auto [dim, unstructuredMask] = masks[0];

  auto gatherScatterPtr = ptr.getDefiningOp<tts::MakeGatherScatterTensorPtrOp>();
  if (!gatherScatterPtr) {
    LLVM_DEBUG(op->emitRemark("PtrAnalysis: not a gather pointer, so the mask "
                              "goes on the access"));
    return nullptr;
  }
  if (dim != gatherScatterPtr.getGatherScatterDim()) {
    LLVM_DEBUG(op->emitRemark("PtrAnalysis: the mask is not on the gathered "
                              "axis, so the mask goes on the access"));
    return nullptr;
  }

  // ONE BIT PER ROW, ON THE ROW'S OWN LANE. The mask is in the access's layout
  // (MaskAnalysis moves it through every conversion up to the access), while
  // the offset stays in the layout it was computed in (a conversion of a gather
  // pointer passes the same op through). The two are read element by element
  // together, so the mask joins the offset's layout.
  Value offset = gatherScatterPtr.getGatherScatterOffset();
  auto offsetTy = cast<RankedTensorType>(offset.getType());
  auto maskTy = cast<RankedTensorType>(unstructuredMask.getType());
  if (offsetTy.getEncoding() && maskTy.getEncoding() &&
      offsetTy.getEncoding() != maskTy.getEncoding())
    unstructuredMask = triton::gpu::ConvertLayoutOp::create(
        builder, loc,
        RankedTensorType::get(maskTy.getShape(), maskTy.getElementType(),
                              offsetTy.getEncoding()),
        unstructuredMask);

  ptr = tts::MakeGatherScatterTensorPtrOp::create(
            builder, loc, gatherScatterPtr.getBase(), offset, unstructuredMask,
            gatherScatterPtr.getGatherScatterDim(),
            gatherScatterPtr.getSizes(), gatherScatterPtr.getMixedStrides(),
            gatherScatterPtr.getMixedOffsets(),
            gatherScatterPtr.getMixedShape(),
            gatherScatterPtr.getBaseOffset())
            .getResult();
  // Clear the mask size for gather/scatter dim. The 0 is a FLAG -- "the box
  // gave up on this axis" -- so the axis has no box left to have a low end of
  // either, and leaving one would name a bound on an extent that is not one.
  mstate.dims[dim] = OpFoldResult(builder.getI32IntegerAttr(0));
  if (mstate.hasLows())
    mstate.lows[dim] = builder.getIndexAttr(0);
  return ptr;
}

namespace mlir {

namespace tts {

SmallVector<OpFoldResult> PtrState::offsetsOf() const {
  SmallVector<OpFoldResult> v;
  for (auto &a : axes)
    v.push_back(a.offset);
  return v;
}
SmallVector<OpFoldResult> PtrState::sizesOf() const {
  SmallVector<OpFoldResult> v;
  for (auto &a : axes)
    v.push_back(a.size);
  return v;
}
SmallVector<OpFoldResult> PtrState::stridesOf() const {
  SmallVector<OpFoldResult> v;
  for (auto &a : axes)
    v.push_back(a.stride);
  return v;
}
SmallVector<OpFoldResult> PtrState::shapeOf() const {
  SmallVector<OpFoldResult> v;
  for (auto &a : axes)
    v.push_back(a.shape);
  return v;
}
SmallVector<int64_t> PtrState::stepsOf() const {
  SmallVector<int64_t> v;
  for (auto &a : axes)
    v.push_back(a.step);
  return v;
}
void PtrState::setAxes(ArrayRef<OpFoldResult> offsets,
                       ArrayRef<OpFoldResult> sizes,
                       ArrayRef<OpFoldResult> strides,
                       ArrayRef<OpFoldResult> shape) {
  axes.clear();
  for (uint64_t i = 0; i < offsets.size(); i++)
    axes.push_back({offsets[i], sizes[i], strides[i], shape[i]});
}

int32_t PtrState::getRank() const {
  // THE FIVE-VECTORS-AGREE ASSERT IS GONE because it cannot be false any more:
  // one axis is one object. What is left is the split, which is still a
  // grouping over these and still only a convention.
  assert((split.empty() ||
          std::accumulate(split.begin(), split.end(), 0) ==
              (int32_t)axes.size()) &&
         "split must account for every state axis");
  return axes.size();
}

int64_t PtrState::stepOf(uint32_t d) const { return axes[d].step; }

bool PtrState::hasStep() const {
  return llvm::any_of(axes, [](const Axis &a) { return a.step != 0; });
}

int32_t PtrState::tensorRank() const {
  return split.empty() ? getRank() : (int32_t)split.size();
}

std::pair<int32_t, int32_t> PtrState::axisRange(int32_t t) const {
  // ONE PAST THE END IS A LEGAL ASK: expand_dims appends there.
  if (t >= tensorRank())
    return {getRank(), getRank()};
  if (split.empty())
    return {t, t + 1};
  int32_t begin = std::accumulate(split.begin(), split.begin() + t, 0);
  return {begin, begin + split[t]};
}

bool PtrState::isEmpty() const {
  return (getRank() == 0 && !source && !scalar && !baseOffset && !flatShape);
}

bool PtrState::hasModulo() const {
  if (flatShape)
    return true;
  for (int32_t i = 0; i < getRank(); i++) {
    if (dimHasModulo(i)) {
      return true;
    }
  }
  return false;
}

bool PtrState::dimHasModulo(uint32_t dim) const {
  assert(
      !isBlockPtr() &&
      "Analysis should not check modulo if PtrState describes block pointer");

  assert(dim < getRank());

  auto intAttr = getIntAttr(axes[dim].shape);
  if (!intAttr.has_value()) {
    return true;
  }

  return intAttr.value() != 0;
}

bool isNotStructured(OpFoldResult offset) {
  auto value = dyn_cast<Value>(offset);
  return value && isa<ShapedType>(value.getType());
}

bool PtrState::dimIsStructured(uint32_t dim) const {
  assert(dim < getRank());

  return !isNotStructured(axes[dim].offset);
}

int32_t PtrState::getNonStructuredDim() const {
  SmallVector<int32_t> dims;
  for (int32_t i = 0; i < getRank(); i++) {
    if (dimIsStructured(i))
      continue;
    dims.emplace_back(i);
  }
  assert(dims.size() == 1 && "must have single non-continuous dimension");
  return dims.front();
}

bool PtrState::noStructuredDimExists() const {
  return getRank() > 0 && llvm::all_of(axes, [](const Axis &a) {
           return isNotStructured(a.offset);
         });
}

bool PtrState::isStructured() const {
  return llvm::all_of(
      axes, [](const Axis &a) { return !isNotStructured(a.offset); });
}

bool PtrState::isBlockPtr() const { return !order.empty(); }

bool isNotSingleDim(Value v) {
  auto shapedTy = dyn_cast<ShapedType>(v.getType());
  if (!shapedTy)
    return false;
  auto valShape = shapedTy.getShape();

  // Make sure there are more than 1 dimensions with size > 1.
  return llvm::find_singleton<int64_t>(
             valShape,
             [](int64_t size, bool) {
               return size > 1 ? (int64_t *)size : nullptr;
             },
             false) == nullptr;
}

// Does this value depend on something READ FROM MEMORY? Asked of the whole
// definition chain, because a loaded coordinate is scaled, floored and
// converted before it becomes an address -- and only the load says so.
static bool dependsOnMemory(Value v, llvm::SmallPtrSet<Operation *, 16> &seen) {
  Operation *def = v.getDefiningOp();
  // A BLOCK ARGUMENT ENDS THE WALK, and ends it as "no": a function parameter
  // or an iter-arg says nothing about data on its own, and claiming otherwise
  // would move values out of the column a reader is meant to act on.
  if (!def || !seen.insert(def).second)
    return false;
  auto iface = dyn_cast<MemoryEffectOpInterface>(def);
  if (iface && iface.hasEffect<MemoryEffects::Read>())
    return true;
  for (Value operand : def->getOperands())
    if (dependsOnMemory(operand, seen))
      return true;
  return false;
}

// Is this type a pointer, or a tensor of them?
static bool isPointerLike(Type t) {
  if (auto shaped = dyn_cast<ShapedType>(t))
    t = shaped.getElementType();
  return isa<triton::PointerType>(t);
}

// The distinct pointer ROOTS feeding this value -- values with no defining op,
// so a function parameter or an iter-arg. Two of them means two bases.
static void collectPointerRoots(Value v,
                               llvm::SmallPtrSet<Operation *, 16> &seen,
                               llvm::SmallPtrSet<void *, 4> &roots) {
  Operation *def = v.getDefiningOp();
  if (!def) {
    if (isPointerLike(v.getType()))
      roots.insert(v.getAsOpaquePointer());
    return;
  }
  if (!seen.insert(def).second)
    return;
  for (Value operand : def->getOperands())
    collectPointerRoots(operand, seen, roots);
}

LogicalResult PtrAnalysis::recordDemotion(Demoted cause, LogicalResult rebuilt,
                                          Value operand) {
  const bool ok = rebuilt.succeeded();
  // A DECLINE IS THE ACCESS'S PROXIMATE CAUSE, so it names itself here. The
  // addptr parks whatever `lastRefusal` holds, and a decline that leaves it
  // empty makes the access report the mechanical consequence instead -- "the
  // pointer was not replaced with tts.make_tptr", which is what happened and
  // never why.
  if (!ok && operand)
    lastRefusal =
        isNotSingleDim(operand)
            ? "the value varies on more than one axis, and a gather pointer "
              "has one gathered axis"
            : "the value could not be rebuilt as an index table";
  if (operand && operand.getDefiningOp()) {
    auto name = operand.getDefiningOp()->getName().getStringRef().str();
    llvm::SmallPtrSet<Operation *, 16> seen;
    if (dependsOnMemory(operand, seen)) {
      ok ? ++demotionCounts.fromMemory : ++demotionCounts.refusedFromMemory;
      ++(ok ? demotionCounts.memoryOps
            : demotionCounts.refusedMemoryOps)[name];
      return rebuilt;
    }
    llvm::SmallPtrSet<Operation *, 16> walked;
    llvm::SmallPtrSet<void *, 4> roots;
    collectPointerRoots(operand, walked, roots);
    if (roots.size() > 1) {
      ok ? ++demotionCounts.manyBases : ++demotionCounts.refusedManyBases;
      ++(ok ? demotionCounts.baseOps : demotionCounts.refusedBaseOps)[name];
      return rebuilt;
    }
    ++(ok ? demotionCounts.otherOps : demotionCounts.refusedOtherOps)[name];
  }
  switch (cause) {
  case Demoted::Rem:
    ok ? ++demotionCounts.rem : ++demotionCounts.refusedRem;
    break;
  case Demoted::Div:
    ok ? ++demotionCounts.div : ++demotionCounts.refusedDiv;
    break;
  case Demoted::Sub:
    ok ? ++demotionCounts.sub : ++demotionCounts.refusedSub;
    break;
  case Demoted::Chosen:
    ok ? ++demotionCounts.chosen : ++demotionCounts.refusedChosen;
    break;
  case Demoted::Other:
    ok ? ++demotionCounts.other : ++demotionCounts.refusedOther;
    break;
  }
  return rebuilt;
}

LogicalResult PtrState::rebuildAsUnsupportedOp(Value operand) {
  if (isNotSingleDim(operand))
    return failure();

  if (!isEmpty())
    return failure();

  // Scalar has been take care early.
  // Assume here must be shape type.
  auto opType = cast<ShapedType>(operand.getType());
  // Skip support for pointer types which could be source of PtrState.
  // This check avoids creating a PtrState with non-structured source.
  if (isa<triton::PointerType>(opType.getElementType()))
    return failure();

  auto opShape = opType.getShape();

  // Setup state for unsupported operation.
  auto indexTy = IndexType::get(operand.getContext());
  auto index0 = IntegerAttr::get(indexTy, APInt(64, 0));
  auto index1 = IntegerAttr::get(indexTy, APInt(64, 1));
  for (auto size : opShape) {
    bool unit = size == 1;
    axes.push_back({unit ? index0 : OpFoldResult(operand),
                    IntegerAttr::get(indexTy, APInt(64, size)),
                    unit ? index0 : index1, index0});
  }
  return success();
}

// `op` becomes the gather dim's offset; nothing else is cleared, as a splatted
// scalar or a parked base has its own slot. A cut state is refused: `op` is one
// value per element, and no single axis of a cut has that many.
LogicalResult PtrState::rebuildAsGatherScatter(Value op, int nonContinuousDim) {
  if (isNotSingleDim(op))
    return failure();
  if (nonContinuousDim >= getRank())
    return failure();
  if (llvm::any_of(split, [](int32_t n) { return n > 1; }))
    return failure();

  // Scalar has been take care early.
  // Assume here must be shape type.
  auto opShape = cast<ShapedType>(op.getType()).getShape();
  // Make sure the op only contribute to nonContinuousDim by check
  // nonContinuousDim is the dimension with size > 1.
  if (opShape[nonContinuousDim] <= 1)
    return failure();

  // Setup state for nonContinuousDim.
  auto indexTy = IndexType::get(op.getContext());
  auto index0 = IntegerAttr::get(indexTy, APInt(64, 0));
  auto index1 = IntegerAttr::get(indexTy, APInt(64, 1));

  axes[nonContinuousDim].offset = op;
  axes[nonContinuousDim].stride = index1;
  axes[nonContinuousDim].shape = index0;

  return success();
}

// Null means zero, so a state that never saw a splat adds nothing.
static OpFoldResult addBaseOffsets(OpFoldResult a, OpFoldResult b, Location loc,
                                   OpBuilder &builder) {
  if (!a)
    return b;
  if (!b)
    return a;
  return addOFRs(a, b, loc, builder);
}

// Where a base offset lands: an axis that does not wrap, preferring one with a
// real stride so a gather rebuild has an index to carry. Offsets are absolute
// and the lowerings SUM them, so any such axis names the same address.
// ONE ANSWER FOR EVERY CALLER THAT HAS TO BUILD A TENSOR OFFSET. Three places
// used to pick a width of their own -- the flatten took it from the tensor the
// term joins, visitOperandExtSI from the extsi's result, the gather rebuild
// wrote i32 -- and nothing made them agree.
Type PtrState::tensorOffsetType(OpBuilder &builder) const {
  Type widest;
  for (auto [ofr, _sz, _st, _sh, _k] : axes) {
    auto v = dyn_cast<Value>(ofr);
    if (!v)
      continue;
    auto t = dyn_cast<RankedTensorType>(v.getType());
    // INTEGERS ONLY, because the next line asks a bit width. `index` has none
    // and getIntOrFloatBitWidth() aborts on it -- widenOffsets below already
    // spells the same test this way.
    if (!t || !isa<IntegerType>(t.getElementType()))
      continue;
    auto e = t.getElementType();
    if (!widest || e.getIntOrFloatBitWidth() > widest.getIntOrFloatBitWidth())
      widest = e;
  }
  // i32 WHEN NOTHING SAYS OTHERWISE, which is what tt.make_range is and what
  // the structured offsets around it index-cast to.
  return widest ? widest : builder.getI32Type();
}

void PtrState::widenOffsets(Type elemTy, OpBuilder &builder, Location loc) {
  if (!elemTy || !isa<IntegerType>(elemTy))
    return;
  for (auto &a : axes) {
    auto &ofr = a.offset;
    auto v = dyn_cast<Value>(ofr);
    if (!v)
      continue;
    auto t = dyn_cast<RankedTensorType>(v.getType());
    if (!t || t.getElementType() == elemTy ||
        !isa<IntegerType>(t.getElementType()) ||
        t.getElementType().getIntOrFloatBitWidth() >=
            elemTy.getIntOrFloatBitWidth())
      continue;
    ofr = arith::ExtSIOp::create(builder, loc, t.clone(elemTy), v).getResult();
  }
}

// The implicit index of a structured axis, MATERIALISED AT THE NEIGHBOUR'S OWN
// RANK: a range along `axis`, raised to that rank and broadcast. It used to be
// a bare rank-1 range, so a `512x1` neighbour -- the same index, one unit axis
// later -- had no answer and the merge failed. It stands in the neighbour's
// layout `enc`: the range in its slice, raised back one axis at a time.
static Value indexAlongAxis(OpBuilder &builder, Location loc,
                            ArrayRef<int64_t> tileShape, uint64_t axis,
                            Type elemTy, Attribute enc = nullptr) {
  Attribute rowEnc = triton::axisEncoding(enc, tileShape.size(), axis);
  if (!rowEnc)
    enc = nullptr;
  auto rowTy = RankedTensorType::get({tileShape[axis]}, elemTy, rowEnc);
  auto i32RowTy =
      RankedTensorType::get({tileShape[axis]}, builder.getI32Type(), rowEnc);
  Value v =
      triton::MakeRangeOp::create(builder, loc, i32RowTy, 0, tileShape[axis])
          .getResult();
  if (elemTy != builder.getI32Type())
    v = arith::ExtSIOp::create(builder, loc, rowTy, v).getResult();
  // Insert the unit axes in increasing order: every position below `d` is
  // already placed by then, so `d` is also the insertion index.
  for (uint64_t d = 0; d < tileShape.size(); d++)
    if (d != axis)
      v = triton::ExpandDimsOp::create(builder, loc, v, d).getResult();
  auto tileTy = RankedTensorType::get(tileShape, elemTy, enc);
  if (tileTy != v.getType())
    v = triton::BroadcastOp::create(builder, loc, tileTy, v).getResult();
  return v;
}

// Merge two states per dim. A wrap forces a base offset onto an axis that does
// not wrap; a mixed dim is flattened, materialising the structured side's
// implicit index; and rhs may add nothing to a wrapped dim, stride included.
// SPLITTING IS NOT A LOCAL DECISION. Two states that meet at an add describe
// the same TENSOR, so where one has split an axis and the other has not, the
// coarser side is split to match -- `p*s == outer*(K*s) + inner*s` is an
// identity whenever K divides the extent, so the alignment costs nothing.
// Returns failure when the two splits of one axis have no common refinement.
// THE LARGEST NUMBER KNOWN TO DIVIDE THIS VALUE, whatever it turns out to be
// at runtime; 0 when the value is 0, which every number divides. A base offset
// is usually a loop's own offset or a program id times a block, and what a
// division has to ask of it is divisibility, not constancy. 1 is "nothing
// known", never a guess.
static int64_t knownDivisorOf(Value v, llvm::DenseMap<Value, int64_t> &known);

static int64_t knownDivisorOf(Value v) {
  llvm::DenseMap<Value, int64_t> known;
  return knownDivisorOf(v, known);
}

// What `v`'s own definition says of its divisor; `ask` answers for the values it reads.
static int64_t divisorByDefinition(Value v,
                                   llvm::function_ref<int64_t(Value)> ask) {
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto forOp = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
    // THE INDUCTION VARIABLE ONLY. An iter-arg is whatever the body yields and
    // this walk does not follow a back edge.
    if (!forOp || arg != forOp.getInductionVar())
      return 1;
    return std::gcd(ask(forOp.getLowerBound()), ask(forOp.getStep()));
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return 1;
  auto of = [&](unsigned i) { return ask(def->getOperand(i)); };
  // A PRODUCT TAKES BOTH FACTORS, a sum, a difference and a choice between two
  // values only what both sides share -- `min(a, b)` is one of them. Only a
  // cast that keeps the value carries divisibility: one that moves it by 2^N
  // moves it off any multiple of a k that does not divide 2^N.
  if (isa<arith::MulIOp>(def)) {
    int64_t a = of(0), b = of(1), prod;
    if (a == 0 || b == 0)
      return 0;
    return __builtin_mul_overflow(a, b, &prod) ? std::max(a, b) : prod;
  }
  if (isa<arith::AddIOp, arith::SubIOp, arith::MinSIOp, arith::MaxSIOp>(def))
    return std::gcd(of(0), of(1));
  if (std::optional<bool> keeps = widthChangeKeepsValue(def))
    return *keeps ? of(0) : 1;
  if (isa<arith::DivSIOp>(def)) {
    auto c = getConstantIntValue(def->getOperand(1));
    int64_t a = of(0);
    if (!c || *c <= 0)
      return 1;
    return a == 0 ? 0 : (a % *c == 0 ? a / *c : 1);
  }
  return 1;
}

static int64_t knownDivisorOf(Value v, llvm::DenseMap<Value, int64_t> &known) {
  if (auto c = getConstantIntValue(v))
    return *c < 0 ? -*c : *c;
  if (!v)
    return 1;
  if (auto it = known.find(v); it != known.end())
    return it->second;
  int64_t d = divisorByDefinition(
      v, [&](Value o) { return knownDivisorOf(o, known); });
  known[v] = d;
  return d;
}

// DOES `k` DIVIDE THIS VALUE -- the question every caller asks of the number
// above.
static bool dividesValue(Value v, int64_t k) {
  if (k <= 1)
    return true;
  int64_t d = knownDivisorOf(v);
  return d == 0 || d % k == 0;
}

static bool dividesOFR(OpFoldResult ofr, int64_t k) {
  if (auto c = getConstantIntValue(ofr))
    return *c % k == 0;
  auto v = dyn_cast<Value>(ofr);
  return v && dividesValue(v, k);
}

// The same number for a term that may be absent; an absent term is 0.
static int64_t knownDivisorOFR(OpFoldResult ofr) {
  if (!ofr)
    return 0;
  if (auto c = getConstantIntValue(ofr))
    return *c < 0 ? -*c : *c;
  auto v = dyn_cast<Value>(ofr);
  return v ? knownDivisorOf(v) : 1;
}

// WHERE EACH ROW OF A ROW CUT STARTS: `(off + q*pitch) op k` for q in
// [0, rows), as a tensor of type `rowsTy`. A run of `pitch` consecutive
// addresses that starts on a multiple of `pitch` never crosses a multiple of a
// `k` that `pitch` divides, so `//` and `%` are constant and stepping by one on
// it: the run is affine and only its start is data.
static Value rowStarts(OpBuilder &builder, Location loc, OpFoldResult off,
                       int64_t pitch, int64_t k, bool isRem,
                       RankedTensorType rowsTy) {
  Type elemTy = rowsTy.getElementType();
  auto i32Ty = rowsTy.clone(builder.getI32Type());
  Value v = triton::MakeRangeOp::create(builder, loc, i32Ty, 0,
                                        rowsTy.getShape()[0])
                .getResult();
  if (elemTy != builder.getI32Type())
    v = arith::ExtSIOp::create(builder, loc, rowsTy, v).getResult();
  // tt.splat, which the linalg conversion turns into a fill; a tensor.splat
  // would reach the layout pass as is.
  auto splat = [&](Value x) {
    return triton::SplatOp::create(builder, loc, rowsTy, x).getResult();
  };
  auto constant = [&](int64_t c) {
    return splat(arith::ConstantOp::create(
        builder, loc, builder.getIntegerAttr(elemTy, c)));
  };
  v = arith::MulIOp::create(builder, loc, v, constant(pitch)).getResult();
  if (off && !hasConstZero(off))
    v = arith::AddIOp::create(
            builder, loc,
            splat(getValueOrCreateCastToIndexLike(
                builder, loc, elemTy, ofrToValue(off, loc, builder))),
            v)
            .getResult();
  if (isRem)
    return arith::RemSIOp::create(builder, loc, v, constant(k)).getResult();
  return arith::DivSIOp::create(builder, loc, v, constant(k)).getResult();
}

// THE LARGEST NUMBER THIS VALUE CANNOT GO BELOW, structurally, where its own
// definition says one; `ask` answers for the values it reads. `isNonNegative`
// is this asked at zero, and that question is the whole soundness argument for
// reading a bit mask as a wrap -- `-3 & 7` is 5 and `-3 rem 8` is -3.
static std::optional<int64_t>
boundByDefinition(Value v,
                  llvm::function_ref<std::optional<int64_t>(Value)> ask) {
  if (auto c = triton::constantIntOrSplat(v))
    return c;
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto forOp = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
    auto step = forOp ? getConstantIntValue(forOp.getStep()) : std::nullopt;
    if (!forOp || arg != forOp.getInductionVar() || !step || *step <= 0)
      return std::nullopt;
    return ask(forOp.getLowerBound());
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return std::nullopt;
  auto of = [&](unsigned i) { return ask(def->getOperand(i)); };
  // A LANE INDEX AND A PROGRAM ID SAY IT THEMSELVES.
  if (auto range = dyn_cast<triton::MakeRangeOp>(def))
    return int64_t(range.getStart());
  if (isa<triton::GetProgramIdOp, triton::GetNumProgramsOp>(def))
    return int64_t(0);
  // A MASK BY A NON-NEGATIVE CLEARS THE SIGN BIT whatever the other side is,
  // and a maximum is at least the larger of the two bounds it has.
  if (isa<arith::AndIOp>(def)) {
    auto a = of(0), b = of(1);
    if ((a && *a >= 0) || (b && *b >= 0))
      return int64_t(0);
    return std::nullopt;
  }
  if (isa<arith::MaxSIOp>(def)) {
    auto a = of(0), b = of(1);
    if (a && b)
      return std::max(*a, *b);
    return a ? a : b;
  }
  if (isa<arith::MinSIOp>(def)) {
    auto a = of(0), b = of(1);
    return (a && b) ? std::optional<int64_t>(std::min(*a, *b)) : std::nullopt;
  }
  // A SUM ADDS ITS BOUNDS. A PRODUCT ONLY WHEN BOTH SIDES ARE NON-NEGATIVE,
  // because a negative factor turns the smaller bound into the larger product.
  if (isa<arith::AddIOp>(def)) {
    auto a = of(0), b = of(1);
    if (!a || !b)
      return std::nullopt;
    int64_t sum;
    return __builtin_add_overflow(*a, *b, &sum) ? std::nullopt
                                                : std::optional<int64_t>(sum);
  }
  if (isa<arith::MulIOp>(def)) {
    auto a = of(0), b = of(1);
    if (!a || !b || *a < 0 || *b < 0)
      return std::nullopt;
    int64_t prod;
    return __builtin_mul_overflow(*a, *b, &prod) ? std::nullopt
                                                 : std::optional<int64_t>(prod);
  }
  // A REMAINDER AND A QUOTIENT OF NON-NEGATIVES ARE NON-NEGATIVE, and 0 is all
  // this needs to say about them.
  if (isa<arith::RemUIOp, arith::DivSIOp, arith::DivUIOp>(def)) {
    auto a = of(0), b = of(1);
    return (a && *a >= 0 && b && *b >= 0) ? std::optional<int64_t>(0)
                                          : std::nullopt;
  }
  if (isa<arith::RemSIOp>(def)) {
    auto a = of(0);
    return (a && *a >= 0) ? std::optional<int64_t>(0) : std::nullopt;
  }
  // A WIDTH CHANGE IS NOT ALWAYS A NO-OP. A sign extension carries the bound;
  // an UNSIGNED widening lands in [0, 2^N) so 0 is a bound even where the
  // input has none; a NARROWING keeps no bound at all, because the value it
  // drops 2^N from can land anywhere.
  if (std::optional<bool> keeps = widthChangeKeepsValue(def)) {
    if (*keeps)
      return of(0);
    if (intWidthOf(def->getResult(0).getType()) <=
        intWidthOf(def->getOperand(0).getType()))
      return std::nullopt;
    auto lo = of(0);
    return (lo && *lo > 0) ? lo : std::optional<int64_t>(0);
  }
  // AND THESE ONLY MOVE THE VALUE'S SHAPE.
  if (isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp,
          triton::ReshapeOp>(def))
    return of(0);
  return std::nullopt;
}

static std::optional<int64_t>
lowerBoundOf(Value v, llvm::DenseMap<Value, std::optional<int64_t>> &known) {
  if (!v)
    return std::nullopt;
  if (auto it = known.find(v); it != known.end())
    return it->second;
  auto lo =
      boundByDefinition(v, [&](Value o) { return lowerBoundOf(o, known); });
  known[v] = lo;
  return lo;
}

static std::optional<int64_t> lowerBoundOf(Value v) {
  llvm::DenseMap<Value, std::optional<int64_t>> known;
  return lowerBoundOf(v, known);
}

static bool isNonNegative(Value v) {
  auto lo = lowerBoundOf(v);
  return lo && *lo >= 0;
}


// EVERY ELEMENT OF THIS TERM IS >= 0, or we do not know. An absent term adds
// nothing, which is the one case that needs no proof.
static bool nonNegativeOFR(OpFoldResult ofr) {
  if (!ofr)
    return true;
  if (auto c = getConstantIntValue(ofr))
    return *c >= 0;
  auto v = dyn_cast<Value>(ofr);
  return v && isNonNegative(v);
}

// `v / k` WHERE THE DIVISION IS KNOWN EXACT -- dividesOFR said so, so nothing
// is lost and no rounding rule is being chosen.
static OpFoldResult divideExactly(OpFoldResult ofr, int64_t k,
                                  const Location loc, OpBuilder &builder) {
  if (auto c = getConstantIntValue(ofr))
    return builder.getIndexAttr(*c / k);
  auto v = cast<Value>(ofr);
  auto d = arith::ConstantOp::create(builder, loc,
                                     builder.getIntegerAttr(v.getType(), k));
  return arith::DivSIOp::create(builder, loc, v, d).getResult();
}

// ONE PLACE, ONE STRING -- see the declaration. The remark says who is
// speaking; `why` is what report-demotions counts, and there is now only one of
// it.
LogicalResult PtrAnalysis::refuse(Operation *op, const char *why) {
  LLVM_DEBUG(op->emitRemark() << "PtrAnalysis: " << why);
  lastRefusal = why;
  return failure();
}

// The same, for the PtrState methods -- they cannot reach the analysis, so the
// name travels out through the Refusal the caller passed in.
static LogicalResult refuse(Operation *op, Refusal *refusal, const char *why,
                            bool fromStep = false) {
  LLVM_DEBUG(op->emitRemark() << "PtrAnalysis: " << why);
  if (refusal)
    *refusal = {why, fromStep};
  return failure();
}

// CUT ONE STATE AXIS IN TWO. The ONLY way a state grows an axis without the
// tensor growing one, and the only place `split` is bumped -- which is what
// tells this apart from expandTensorAxis below. The caller has already written
// the outer half into `axes[d]`; this appends the inner one.
// GIVE THE TENSOR A NEW AXIS, and give the state the one state axis that
// carries it. The counterpart of cutStateAxis: that one leaves the tensor's
// rank alone and bumps `split`, this one raises both by one. Naming them apart
// is the whole difference -- both used to be an insert into `sizes`.
static void expandTensorAxis(PtrState &st, int32_t t, uint32_t at,
                             PtrState::Axis a) {
  st.axes.insert(st.axes.begin() + at, a);
  if (!st.split.empty())
    st.split.insert(st.split.begin() + t, 1);
}

// AND TAKE ONE BACK. A widened axis is stride 0 throughout, which makes its
// split meaningless, so the group collapses to the one axis that is left.
static void collapseTensorAxisGroup(PtrState &st, int32_t t, uint32_t b,
                                    uint32_t e) {
  st.axes.erase(st.axes.begin() + b + 1, st.axes.begin() + e);
  st.split[t] = 1;
}

static void cutStateAxis(PtrState &st, int32_t t, uint32_t d,
                         PtrState::Axis inner) {
  if (st.split.empty())
    st.split.assign(st.tensorRank(), 1);
  st.axes.insert(st.axes.begin() + d + 1, inner);
  st.split[t] += 1;
}

static LogicalResult splitAxisBy(PtrState &st, int32_t t, int64_t k,
                                 int64_t outerStride, int64_t innerStride,
                                 OpBuilder &builder) {
  auto [b, e] = st.axisRange(t);
  assert(e == b + 1 && "only an unsplit axis is split here");
  auto n = getConstantIntValue(st.axes[b].size);
  if (!n || k <= 1 || *n % k != 0 || !hasConstZero(st.axes[b].shape) ||
      st.stepOf(b))
    return failure();
  st.axes[b].size = builder.getIndexAttr(*n / k);
  st.axes[b].stride = builder.getIndexAttr(outerStride);
  cutStateAxis(st, t, b,
               {builder.getIndexAttr(0), builder.getIndexAttr(k),
                builder.getIndexAttr(innerStride), builder.getIndexAttr(0)});
  return success();
}

// CUT ONE STATE AXIS OF A GROUP THAT MAY ALREADY BE SPLIT. splitAxisBy above
// takes a tensor axis and refuses one that has been cut; this takes the state
// axis, so a group can be refined again. `k` is the INNER extent either way.
//
// `p*s == outer*(k*s) + inner*s` is an identity, so a plain axis costs nothing.
// A WRAPPED ONE SURVIVES ONLY WHEN THE WRAP IS THE NEW OUTER STRIDE: at W ==
// s*k the outer term is a whole number of laps and vanishes, `(o*W + i*s) mod W
// == i*s`, so the wrap goes with it. Any other W mixes the two halves and no
// pair of per-axis wraps says it.
//
// A WRAP THAT A ROW CUT CAN READ is the other way through, and only where the
// other side already gathers the outer half (`rows` names its index's type).
// At s*k | W and s*k | offset each run of k stays inside one lap:
// `(off + (q*k + i)*s) mod W == ((off + q*k*s) mod W) + i*s`, so the inner half
// keeps the stride and the outer half is the gather index of the row starts.
struct RowGather {
  RankedTensorType rows;
  Location loc;
};

static LogicalResult refineStateAxis(PtrState &st, int32_t t, uint32_t d,
                                     int64_t k, OpBuilder &builder,
                                     Refusal *refusal = nullptr,
                                     const RowGather *rows = nullptr) {
  // AN INDEX TABLE IS NOT CUT. Its offset is one value per element, and
  // `p*s == outer*(k*s) + inner*s` says nothing about data.
  if (!st.dimIsStructured(d))
    return failure();
  auto n = getConstantIntValue(st.axes[d].size);
  auto s = getConstantIntValue(st.axes[d].stride);
  // A STEPPED AXIS IS NOT CUT, AND THE CALLER HAS TO HEAR WHY. `p // m` over
  // runs of m does not separate into `q` and `r` terms when p is split at k,
  // so the cut has no answer here. Saying so is not cosmetic: `fromStep` is
  // what un-mints the step and visits again, and without it this address falls
  // TWO rungs where every other step refusal costs one.
  if (st.stepOf(d)) {
    if (refusal)
      *refusal = {"one axis cannot both step and split", true};
    return failure();
  }
  if (!n || !s || k <= 1 || *n % k != 0)
    return failure();
  int64_t outerStride = *s * k;
  OpFoldResult innerOffset = builder.getIndexAttr(0);
  OpFoldResult innerShape = builder.getIndexAttr(0);
  if (!hasConstZero(st.axes[d].shape)) {
    auto w = getConstantIntValue(st.axes[d].shape);
    if (w && *w != outerStride && rows && *s > 0 && *w % outerStride == 0 &&
        rows->rows.getShape()[0] == *n / k &&
        dividesOFR(st.axes[d].offset, outerStride) &&
        nonNegativeOFR(st.axes[d].offset)) {
      st.axes[d] = {rowStarts(builder, rows->loc, st.axes[d].offset,
                              outerStride, *w, /*isRem=*/true, rows->rows),
                    builder.getIndexAttr(*n / k), builder.getIndexAttr(1),
                    builder.getIndexAttr(0)};
      cutStateAxis(st, t, d,
                   {builder.getIndexAttr(0), builder.getIndexAttr(k),
                    builder.getIndexAttr(*s), builder.getIndexAttr(0)});
      return success();
    }
    // A WRAP THAT DIVIDES THE OUTER STRIDE IS WHOLE LAPS TOO, and when the inner
    // half walks whole laps of it from a lap boundary the wrap is a split:
    // `(off + o*s*k + (a*(W/s) + b)*s) mod W == b*s` for W | s*k, s | W,
    // (W/s) | k and W | off, s > 0 and off >= 0 (a remainder keeps the
    // dividend's sign). The inner half is cut once more, stride 0 on the
    // laps, and no wrap is left for a DMA to walk piece by piece.
    if (w && *w != outerStride && *w > 0 && *s > 0 &&
        outerStride % *w == 0 && *w % *s == 0 && k % (*w / *s) == 0 &&
        k > *w / *s && dividesOFR(st.axes[d].offset, *w) &&
        nonNegativeOFR(st.axes[d].offset)) {
      int64_t lap = *w / *s;
      st.axes[d].offset = builder.getIndexAttr(0);
      st.axes[d].shape = builder.getIndexAttr(0);
      st.axes[d].size = builder.getIndexAttr(*n / k);
      st.axes[d].stride = builder.getIndexAttr(0);
      cutStateAxis(st, t, d,
                   {builder.getIndexAttr(0), builder.getIndexAttr(k / lap),
                    builder.getIndexAttr(0), builder.getIndexAttr(0)});
      cutStateAxis(st, t, d + 1,
                   {builder.getIndexAttr(0), builder.getIndexAttr(lap),
                    builder.getIndexAttr(*s), builder.getIndexAttr(0)});
      return success();
    }
    if (!w || *w != outerStride)
      return failure();
    // THE WRAP AND THE OFFSET BOTH RIDE THE INNER HALF. `(off + o*W + i*s) mod
    // W
    // == (off + i*s) mod W`: the outer term is whole laps and vanishes, and
    // what is left is the inner one -- offset included, because it sits INSIDE
    // the modulo and moving it to the outer would take it back out.
    outerStride = 0;
    innerOffset = st.axes[d].offset;
    innerShape = st.axes[d].shape;
    // AND A WRAP THE INNER HALF CANNOT REACH IS NOT A WRAP. The cut can leave
    // the walk short of the boundary -- offset 0 over `[0, s, .., (k-1)*s]`
    // stops one stride below W -- and make_tptr's verifier refuses a fact that
    // is not one.
    if (triton::wrapNeverFires(innerShape, innerOffset,
                               builder.getIndexAttr(*s), k))
      innerShape = builder.getIndexAttr(0);
    st.axes[d].offset = builder.getIndexAttr(0);
    st.axes[d].shape = builder.getIndexAttr(0);
  }
  st.axes[d].size = builder.getIndexAttr(*n / k);
  st.axes[d].stride = builder.getIndexAttr(outerStride);
  cutStateAxis(st, t, d,
               {innerOffset, builder.getIndexAttr(k),
                builder.getIndexAttr(*s), innerShape});
  return success();
}

// THE COARSEST FACTORISATION BOTH REFINE TO, as extents. A factorisation's cut
// points are its suffix products, and two of them meet only when the union of
// those is a single divisibility chain -- [2,3] against [3,2] has no common
// refinement and this is where that is noticed.
static std::optional<SmallVector<int64_t>>
commonRefinement(ArrayRef<int64_t> a, ArrayRef<int64_t> b) {
  SmallVector<int64_t> cuts;
  auto suffixes = [&](ArrayRef<int64_t> f) {
    int64_t p = 1;
    for (int i = f.size() - 1; i > 0; i--) {
      p *= f[i];
      cuts.push_back(p);
    }
  };
  suffixes(a);
  suffixes(b);
  llvm::sort(cuts, std::greater<int64_t>());
  cuts.erase(llvm::unique(cuts), cuts.end());
  int64_t total = 1;
  for (auto x : a)
    total *= x;
  SmallVector<int64_t> sizes;
  int64_t prev = total;
  // A CUT AT THE WHOLE EXTENT is an outer factor of 1 -- `p // K` over one
  // run of K -- and refines to an axis of extent 1, not to nothing.
  for (auto c : cuts) {
    if (c <= 1 || c > prev || prev % c != 0)
      return std::nullopt;
    sizes.push_back(prev / c);
    prev = c;
  }
  sizes.push_back(prev);
  return sizes;
}

// Cut one tensor axis's group down to `target`, one state axis at a time.
static LogicalResult refineTo(PtrState &st, int32_t t,
                              ArrayRef<int64_t> target, OpBuilder &builder,
                              Refusal *refusal = nullptr,
                              const RowGather *rows = nullptr) {
  uint32_t d = st.axisRange(t).first;
  for (size_t j = 0; j < target.size(); j++, d++) {
    if (d >= st.axisRange(t).second)
      return failure();
    auto n = getConstantIntValue(st.axes[d].size);
    if (!n)
      return failure();
    if (*n == target[j])
      continue;
    if (*n > target[j]) {
      if (*n % target[j] != 0 ||
          refineStateAxis(st, t, d, *n / target[j], builder, refusal, rows)
                  .failed())
        return failure();
      continue;
    }
    // ALREADY FINER: a run of axes that multiplies to the target's extent is
    // that extent cut further, which the next round of alignSplits gives the
    // other side too.
    int64_t prod = *n;
    while (prod < target[j] && d + 1 < (uint32_t)st.axisRange(t).second) {
      auto m = getConstantIntValue(st.axes[d + 1].size);
      if (!m)
        return failure();
      prod *= *m;
      d++;
    }
    if (prod != target[j])
      return failure();
  }
  return success();
}

// THE ROW CUT A SIDE OFFERS on tensor axis `t`: the type of the index its
// split group gathers by, or none.
static std::optional<RankedTensorType> rowIndexType(const PtrState &st,
                                                    int32_t t) {
  auto [b, e] = st.axisRange(t);
  if (e - b < 2)
    return std::nullopt;
  for (auto d = b; d < e; d++)
    if (!st.dimIsStructured(d))
      if (auto v = dyn_cast<Value>(st.axes[d].offset))
        if (auto ty = dyn_cast<RankedTensorType>(v.getType());
            ty && ty.getRank() == 1)
          return ty;
  return std::nullopt;
}

// MAKE THE TWO SIDES AGREE ON WHERE THE AXIS IS CUT, not merely on how many
// times. addState reads state axis i of both as one axis, so [4, 64] against
// [128, 2] used to merge and keep the left side's extents -- a wrong answer
// rather than a refusal. Both are refined to their common refinement instead.
static LogicalResult alignSplits(PtrState &a, PtrState &b, OpBuilder &builder,
                                 Refusal *refusal = nullptr,
                                 std::optional<Location> loc = std::nullopt) {
  if (a.tensorRank() != b.tensorRank())
    return failure();
  for (int32_t t = 0; t < a.tensorRank(); t++) {
    SmallVector<int64_t> ea, eb;
    auto extents = [&](const PtrState &st, SmallVector<int64_t> &out) {
      auto [x, y] = st.axisRange(t);
      for (auto i = x; i < y; i++) {
        auto n = getConstantIntValue(st.axes[i].size);
        if (!n)
          return false;
        out.push_back(*n);
      }
      return true;
    };
    // A CUT CAN CUT TWICE -- a wrap that turns into a split adds its laps as an
    // axis of their own -- so the sides are aligned again until they agree, or
    // until a round leaves both sides as they were.
    SmallVector<int64_t> lastA, lastB;
    for (bool first = true;; first = false) {
      ea.clear();
      eb.clear();
      if (!extents(a, ea) || !extents(b, eb))
        return failure();
      if (ea == eb)
        break;
      bool stalled = !first && ea == lastA && eb == lastB;
      lastA = ea;
      lastB = eb;
      auto target = commonRefinement(ea, eb);
      auto rowsA = loc ? rowIndexType(b, t) : std::nullopt;
      auto rowsB = loc ? rowIndexType(a, t) : std::nullopt;
      std::optional<RowGather> forA, forB;
      if (rowsA)
        forA = RowGather{*rowsA, *loc};
      if (rowsB)
        forB = RowGather{*rowsB, *loc};
      if (stalled || !target ||
          refineTo(a, t, *target, builder, refusal, forA ? &*forA : nullptr)
              .failed() ||
          refineTo(b, t, *target, builder, refusal, forB ? &*forB : nullptr)
              .failed()) {
        // A ROW CUT THE OTHER SIDE CANNOT FOLLOW is the division's to take
        // back: the retry un-mints it and the address keeps the rung it had.
        if (refusal && (rowsA || rowsB))
          *refusal = {"the other side cannot be cut into the rows a division "
                      "gathers",
                      true};
        return failure();
      }
    }
  }
  return success();
}

// BOTH SIDES DESCRIBING ONE AXIS THE SAME WAY is the precondition every merge
// has, and it is the same question for a sum and a product. The aligned copies
// go out through `lhs`/`rhs`, so the bodies read `lhs.axes[i].stride` and mean
// "state axis i of BOTH sides" -- which is what keeps the split invisible to
// them. The result's own `split` and `step` are filled in here too.
//
// mulState reaches the last guard with one side a scalar, so it cannot fire
// there; carrying it anyway is what makes this ONE question rather than two
// that drift.
// THE MERGED AXES, built column by column and assembled once. addState and
// mulState fill offset and stride in one pass over the axes and the wrap in a
// second, which is why these arrive as four lists rather than as axes. The step
// is not merged at all -- it is read off whichever side had one, the pair
// having already been checked to agree by alignForMerge.
static void assembleAxes(PtrState &out, const PtrState &lhs,
                         const PtrState &rhs, ArrayRef<OpFoldResult> offsets,
                         ArrayRef<OpFoldResult> sizes,
                         ArrayRef<OpFoldResult> strides,
                         ArrayRef<OpFoldResult> shape) {
  assert(offsets.size() == sizes.size() && offsets.size() == strides.size() &&
         offsets.size() == shape.size());
  out.axes.clear();
  for (uint64_t i = 0; i < offsets.size(); i++) {
    int64_t step = 0;
    if (i < (uint64_t)lhs.getRank())
      step = lhs.stepOf(i) ? lhs.stepOf(i) : rhs.stepOf(i);
    out.axes.push_back({offsets[i], sizes[i], strides[i], shape[i], step});
  }
}

LogicalResult PtrState::alignForMerge(const PtrState &lhsIn,
                                      const PtrState &rhsIn, PtrState &lhs,
                                      PtrState &rhs, Operation *op,
                                      OpBuilder &builder, Refusal *refusal) {
  lhs = lhsIn;
  rhs = rhsIn;
  Refusal splitWhy;
  if (alignSplits(lhs, rhs, builder, &splitWhy, op->getLoc()).failed()) {
    return refuse(op, refusal,
                  splitWhy.why ? splitWhy.why
                               : "the two sides split an axis differently",
                  splitWhy.fromStep);
  }
  split = lhs.split;
  // A STEP IS AN AXIS FACT AND BOTH SIDES DESCRIBE THE SAME AXES, so two
  // different steps on one axis have no single index to offer.
  for (int32_t d = 0; d < lhs.getRank(); d++) {
    if (lhs.stepOf(d) && rhs.stepOf(d) &&
        lhs.stepOf(d) != rhs.stepOf(d)) {
      return refuse(op, refusal,
                    "the two sides step one axis by different periods", true);
    }
    // AND A STEP MEETING A WRAP IS THE SAME REFUSAL, one operand later. `x % W`
    // and `x // K` off ONE value land in different terms of the same address,
    // so the two arrive here rather than at the division -- which is where the
    // guard used to be, and only there.
    if ((lhs.stepOf(d) && !hasConstZero(rhs.axes[d].shape)) ||
        (rhs.stepOf(d) && !hasConstZero(lhs.axes[d].shape))) {
      return refuse(op, refusal, "one axis cannot both step and wrap", true);
    }
    // AND IT CANNOT STEP AND GATHER. The other half of `x % W` reaches the
    // address as an unstructured term on the same axis; two index functions,
    // one axis.
    if ((lhs.stepOf(d) && !rhs.dimIsStructured(d)) ||
        (rhs.stepOf(d) && !lhs.dimIsStructured(d))) {
      return refuse(op, refusal, "one axis cannot both step and gather", true);
    }
    // AND IT CANNOT STEP AND RUN. `p // K` and a plain `p` are two index
    // functions again -- which is how `p % K` arrives once stage 2 has
    // rewritten it to `p` -- and `(p//K)*a + p*b` is not `(p//K)*(a+b)`.
    if ((lhs.stepOf(d) && !rhs.stepOf(d) &&
         !hasConstZero(rhs.axes[d].stride)) ||
        (rhs.stepOf(d) && !lhs.stepOf(d) &&
         !hasConstZero(lhs.axes[d].stride))) {
      return refuse(op, refusal, "one axis cannot both step and run", true);
    }
  }
  // THE STEP IS NOT MERGED HERE. `axes` is still empty at this point -- the
  // caller fills it column by column -- so whichever side carries the step is
  // read back at assembly, which is also where the axis it belongs to exists.
  return success();
}

// ONE AXIS WHERE ONE SIDE'S INDEX IS DATA. A structured axis is `offset +
// p*stride`; an unstructured one is a tensor of indices, and the two do not add
// term by term. This is the whole of how they meet -- which side supplies the
// axis, when an implicit index has to be materialised so it does not fold away,
// and what width the merged index is built at.
// BOTH SIDES HAVE SOMETHING ON THIS AXIS AND ONE OF THEM IS DATA, so there is
// no pair of (offset, stride) that says the sum. The way out is to fold the
// whole term into ONE index tensor and leave the stride at 1: the offset
// becomes `offset * stride` and the address is read off the index. Two
// different reasons arrive here -- an implicit index that has to be
// materialised, and upstream's own case of two differing strides -- and the
// block says which is which where they part.
LogicalResult PtrState::foldDimOntoOneIndex(
    const PtrState &lhsState, const PtrState &rhsState,
    ArrayRef<OpFoldResult> lhsOffsets, uint64_t i,
    SmallVectorImpl<OpFoldResult> &offsets,
    SmallVectorImpl<OpFoldResult> &strides, Operation *op, OpBuilder &builder,
    Refusal *refusal) {
  auto loc = op->getLoc();
  OpFoldResult lhsOffset = lhsOffsets[i];
  OpFoldResult rhsOffset = rhsState.axes[i].offset;
  OpFoldResult lhsStride = lhsState.axes[i].stride;
  OpFoldResult rhsStride = rhsState.axes[i].stride;
  bool lhsNoIndex = hasConstZero(lhsStride);
  bool rhsNoIndex = hasConstZero(rhsStride);
  // If stride is 0 which will happen after
  // visitOperandExpandDims/visitOperandSplat, we set the stride to 1 to
  // mul it with offset.
  if (hasConstZero(lhsStride)) {
    assert(lhsState.dimIsStructured(i) &&
           !rhsState.dimIsStructured(i) &&
           "If lhs stride is zero, it must be structured and rhs "
           "stride is unstructured");
    lhsStride = builder.getIndexAttr(1);
  }
  if (hasConstZero(rhsStride)) {
    assert(rhsState.dimIsStructured(i) &&
           !lhsState.dimIsStructured(i) &&
           "If rhs stride is zero, it must be structured and lhs "
           "stride is unstructured");
    rhsStride = builder.getIndexAttr(1);
  }

  // If both offset and stride not equal, we merge 2 PtrStates by change
  // offset * stride into (offset * stride) * 1 where new offset is
  // offset * stride and new stride is set to 1.
  // Then we'll have strides equal as 1, and merge them as PtrState with
  // same strides.
  // TWO REASONS REACH THIS BLOCK AND THEY ARE NOT THE SAME QUESTION.
  //   mixedDim  one side's index k is implicit and the other's is
  //             spelled out per element, so the implicit one has to be
  //             materialised or it folds away.
  //   normalise upstream's own reason: the two strides differ and both
  //             are forced to 1. Reachable only with BOTH sides
  //             unstructured, where flatten takes the `offset * stride`
  //             path and does exactly what it always did -- which the
  //             assert below is here to keep true.
  bool mixedDim =
      lhsState.dimIsStructured(i) != rhsState.dimIsStructured(i);
  bool normaliseStrides = lhsOffset != rhsOffset && lhsStride != rhsStride;
  assert((mixedDim || !normaliseStrides ||
          (!lhsState.dimIsStructured(i) &&
           !rhsState.dimIsStructured(i))) &&
         "the stride-normalising arm should only ever see two "
         "unstructured sides");
  bool flattened = false;
  if (mixedDim || normaliseStrides) {
    // THE MERGE'S WIDTH IS THE WIDER OF THE TWO STATES. Asking either
    // side alone gives the wrong answer: the structured side has no
    // tensor offset to read a width off, and it is the side whose
    // implicit index is about to be materialised.
    Type mergedTy = lhsState.tensorOffsetType(builder);
    Type rhsTy = rhsState.tensorOffsetType(builder);
    if (rhsTy.getIntOrFloatBitWidth() > mergedTy.getIntOrFloatBitWidth())
      mergedTy = rhsTy;
    // ONE CAST RULE, AND IT IS NOT OURS TO WRITE. This was spelled
    // out here -- index_cast, extsi, trunci -- and three more times in
    // the repo. It is getValueOrCreateCastToIndexLike, which MLIR
    // already ships, and ofrToValue is the materialising half.
    //
    // THE COPY'S ARMS WERE IN AN ORDER THAT CANNOT BE RIGHT: the
    // index SOURCE test came BEFORE the same-type test, so index to
    // index would emit an invalid arith.index_cast, and an index
    // TARGET fell through to getIntOrFloatBitWidth(), which asserts on
    // IndexType. Neither is reachable, and tensorOffsetType above now
    // skips `index` rather than aborting on it.
    auto toElem = [&](OpFoldResult ofr, Type elemTy) -> Value {
      return getValueOrCreateCastToIndexLike(
          builder, loc, elemTy, ofrToValue(ofr, loc, builder));
    };
    // A WRAP ON THE STRUCTURED SIDE IS ITS OWN TERM'S MODULUS: the merged dim
    // has shape 0, so the `% W` has to be spelled in the term it wrapped.
    auto wrapTerm = [&](const PtrState &st, Value term, Type elemTy,
                        RankedTensorType rowTy) -> OpFoldResult {
      if (!st.dimHasModulo(i))
        return OpFoldResult(term);
      Value w = tensor::SplatOp::create(builder, loc, rowTy,
                                        toElem(st.axes[i].shape, elemTy))
                    .getResult();
      return OpFoldResult(
          arith::RemSIOp::create(builder, loc, term, w).getResult());
    };
    auto flatten = [&](const PtrState &st, OpFoldResult off,
                       OpFoldResult strd, OpFoldResult tyLike,
                       bool noIndex) -> OpFoldResult {
      if (!st.dimIsStructured(i)) {
        OpFoldResult s = expandOFRIndex(strd, off, loc, builder);
        return mulOFRs(off, s, loc, builder);
      }
      auto tyValue = dyn_cast<Value>(tyLike);
      if (!tyValue)
        return mulOFRs(off, strd, loc, builder);
      auto shapedTy = dyn_cast<ShapedType>(tyValue.getType());
      // THE NEIGHBOUR'S RANK IS ITS OWN. A collapsed rank-1 term names
      // this dim with its only axis; a term at the state's rank names
      // it with axis i. Anything else does not say which axis it is.
      if (!shapedTy || (shapedTy.getRank() != 1 &&
                        shapedTy.getRank() != lhsState.getRank()))
        return OpFoldResult();  // caller turns this into a failure
      uint64_t nbAxis = shapedTy.getRank() == 1 ? 0 : i;
      // SHAPE FROM THE NEIGHBOUR, WIDTH FROM THE MERGE. The row has to
      // be as long as the term it joins; how wide it stands is the one
      // answer both sides agreed on above.
      Type elemTy = mergedTy;
      Attribute enc = nullptr;
      if (auto ranked = dyn_cast<RankedTensorType>(shapedTy))
        enc = ranked.getEncoding();
      auto rowTy = RankedTensorType::get(shapedTy.getShape(), elemTy, enc);
      Value base = tensor::SplatOp::create(builder, loc, rowTy,
                                           toElem(off, elemTy))
                       .getResult();
      if (noIndex)
        return wrapTerm(st, base, elemTy, rowTy);
      Value range = indexAlongAxis(builder, loc, shapedTy.getShape(),
                                   nbAxis, elemTy, enc);
      Value scale = tensor::SplatOp::create(builder, loc, rowTy,
                                            toElem(strd, elemTy))
                        .getResult();
      Value scaled =
          arith::MulIOp::create(builder, loc, range, scale).getResult();
      return wrapTerm(
          st, arith::AddIOp::create(builder, loc, base, scaled).getResult(),
          elemTy, rowTy);
    };
    OpFoldResult newLhs = flatten(lhsState, lhsOffset, lhsStride,
                                  lhsState.dimIsStructured(i) ? rhsOffset
                                                              : lhsOffset,
                                  lhsNoIndex);
    OpFoldResult newRhs = flatten(rhsState, rhsOffset, rhsStride,
                                  rhsState.dimIsStructured(i) ? lhsOffset
                                                              : rhsOffset,
                                  rhsNoIndex);
    if (!newLhs || !newRhs) {
      return refuse(
          op, refusal,
          "cannot materialise the implicit index of a structured dim "
          "being merged with an unstructured one");
    }
    // A GUARD, NOT A CAPABILITY BOUNDARY. The two halves are built at
    // the rank of the term each JOINED, so they disagree only when this
    // dim carries two spellings of its offset -- and the invariant that
    // says it cannot is kept at the source: an offset stands at the
    // state's rank, so visitOperandExpandDims moves it with the rank.
    // Reaching here means that broke; the refusal lands the access on a
    // gather rather than building `addi(tensor<64xi32>,
    // tensor<64x1xi32>)`, which does not verify and which took
    // resnet18's first conv down for the length of "Refactoring F2".
    {
      auto lhsV = dyn_cast<Value>(newLhs);
      auto rhsV = dyn_cast<Value>(newRhs);
      if (bool(lhsV) != bool(rhsV) ||
          (lhsV && rhsV && lhsV.getType() != rhsV.getType())) {
        return refuse(op, refusal,
                      "the two flattened halves of a merged dim do not "
                      "stand at the same rank");
      }
    }
    lhsOffset = newLhs;
    rhsOffset = newRhs;
    // Set both strides to 1.
    lhsStride = builder.getIndexAttr(1);
    rhsStride = builder.getIndexAttr(1);
    flattened = true;
  }

  if (lhsStride == rhsStride) {
    // For case like lhs_offset * stride + rhs_offset * stride, it is
    // same as (lhs_offset + rhs_offset) * stride. We can just add the
    // offsets and reuse the stride like this:
    //   axes[i].offset = lhsOffset + rhsOffset
    //   axes[i].stride = lhsStride
    // Expand structured offset since unstructured offset has tensor
    // type. Skipped when the dim was flattened above: both sides are
    // already per-element tensors there, and the structured side's
    // index is IN one of them rather than still implicit.
    if (!flattened) {
      // AND THE EXPANSION MUST NOT NARROW. expandOFRIndex gives one side the
      // OTHER side's element type, so an offset standing in `index` could meet
      // an i32 tensor and lose its high bits -- silently, and only on the
      // buffers big enough to have them.
      //
      // AN ASSERT AND NOT AN ARM, because the two sides here already AGREE on
      // structuredness: a dim where they differ went through the flatten above,
      // which takes the WIDER of the two states. Agreeing sides come from one
      // program expression and carry its width, so the narrowing case has no
      // input to demote -- probed 0 over 312 lit files and 462 kernels, and
      // this is what keeps that true.
      [[maybe_unused]] constexpr const char *kNoNarrowing =
          "a merge may not narrow an offset to the other side's width";
      [[maybe_unused]] auto narrows = [&](OpFoldResult src,
                                          OpFoldResult tgt) {
        auto tgtValue = dyn_cast<Value>(tgt);
        if (!tgtValue || !isa<ShapedType>(tgtValue.getType()))
          return false;
        unsigned want = intWidthOf(tgtValue.getType());
        // THE STATE RAISES EVERY INTEGER SCALAR TO `index`, so a type read off
        // the offset is not the width the VALUE needs. Walk back through the
        // casts that kept it and ask the one that minted it.
        auto srcValue = dyn_cast<Value>(src);
        unsigned have = 64u;
        if (srcValue) {
          Value root = srcValue;
          while (Operation *def = root.getDefiningOp()) {
            std::optional<bool> keeps = widthChangeKeepsValue(def);
            if (!keeps || !*keeps)
              break;
            root = def->getOperand(0);
          }
          have = intWidthOf(root.getType());
        }
        if (have <= want)
          return false;
        auto c = getConstantIntValue(src);
        return !c || !APInt(64, *c, /*isSigned=*/true).isSignedIntN(want);
      };
      if (!lhsState.dimIsStructured(i)) {
        assert(!narrows(rhsOffset, lhsOffset) && kNoNarrowing);
        rhsOffset = expandOFRIndex(rhsOffset, lhsOffset, loc, builder);
      } else {
        assert(!narrows(lhsOffset, rhsOffset) && kNoNarrowing);
        lhsOffset = expandOFRIndex(lhsOffset, rhsOffset, loc, builder);
      }
    }
    // Add offsets.
    offsets.push_back(addOFRs(lhsOffset, rhsOffset, loc, builder));
    // Reuse stride.
    strides.push_back(lhsStride);
  } else {
    // Assert that offsets are equal if strides are not equal.
    // This is because we are already forcing the strides to be
    // equal to 1 earlier for case both offsets and strides not equal.
    assert(lhsOffset == rhsOffset &&
           "If strides are not equal, offsets must be equal");
    // For case like offset * lhs_stride + offset * rhs_stride, it is
    // same as offset * (lhs_stride + rhs_stride). We can just add the
    // strides and reuse the offset like this:
    //   axes[i].offset = lhsOffset
    //   axes[i].stride = lhsStride + rhsStride

    // Reuse offsets.
    offsets.push_back(lhsOffset);
    // Add strides.
    strides.push_back(addOFRs(lhsStride, rhsStride, loc, builder));
  }
  return success();
}

LogicalResult PtrState::mergeDimWithUnstructured(
    const PtrState &lhsState, const PtrState &rhsState,
    ArrayRef<OpFoldResult> lhsOffsets, uint64_t i,
    SmallVectorImpl<OpFoldResult> &offsets,
    SmallVectorImpl<OpFoldResult> &strides, bool isAnalysisingUnstructured,
    Operation *op, OpBuilder &builder, Refusal *refusal) {
  auto loc = op->getLoc();
  if (isAnalysisingUnstructured) {
    if (hasConstZero(lhsState.axes[i].stride) &&
        hasConstZero(lhsOffsets[i])) {
      // If lhs is not for dim i, we can just use rhs's stride and offset.
      offsets.push_back(rhsState.axes[i].offset);
      strides.push_back(rhsState.axes[i].stride);
    } else if (hasConstZero(rhsState.axes[i].stride) &&
               hasConstZero(rhsState.axes[i].offset)) {
      // If rhs is not for dim i, we can just use lhs's stride and offset.
      offsets.push_back(lhsOffsets[i]);
      strides.push_back(lhsState.axes[i].stride);
    } else if (foldDimOntoOneIndex(lhsState, rhsState, lhsOffsets, i, offsets,
                                   strides, op, builder, refusal)
                   .failed()) {
      return failure();
    }
  } else {
    // Set stride to 1 when not continuous.
    strides.push_back(builder.getIndexAttr(1));
    // New offset is offset * stride.
    auto newLhsOffset = lhsOffsets[i];
    auto newRhsOffset = rhsState.axes[i].offset;
    // Just propagate the unstructured offset to the result to track the
    // unstructured dimension. The real address calculation will be done
    // later in the PtrAnalysis::visitOperandAddptr.
    auto newOffset =
        lhsState.dimIsStructured(i) ? newRhsOffset : newLhsOffset;
    offsets.push_back(newOffset);
  }
  return success();
}

LogicalResult PtrState::addState(const PtrState &lhsIn, const PtrState &rhsIn,
                                 bool isAnalysisingUnstructured, Operation *op,
                                 OpBuilder &builder, Refusal *refusal) {
  assert(isEmpty());
  PtrState lhsState, rhsState;
  if (alignForMerge(lhsIn, rhsIn, lhsState, rhsState, op, builder, refusal)
          .failed())
    return failure();
  // BUILT COLUMN BY COLUMN, ASSEMBLED ONCE. The wrap is decided in a second
  // pass over the axes, so the four cannot be filled axis at a time.
  SmallVector<OpFoldResult> offsets, sizes, strides, shape;
  assert(lhsState.getRank() == rhsState.getRank());
  auto loc = op->getLoc();

  if (lhsState.source && rhsState.source) {
    return refuse(op, refusal,
                  "do not support adding two pointer states that both have "
                  "base pointers");
  }

  source = lhsState.source ? lhsState.source : rhsState.source;

  if (lhsState.scalar && rhsState.scalar) {
    auto addOp =
        arith::AddIOp::create(builder, loc, lhsState.scalar, rhsState.scalar);
    scalar = addOp.getResult();
  } else if (lhsState.getRank() == 0) { // both lhs and rhs are scalars
    scalar = lhsState.scalar ? lhsState.scalar : rhsState.scalar;
  }

  if (!lhsState.isStructured() && !rhsState.isStructured()) {
    if (lhsState.getNonStructuredDim() != rhsState.getNonStructuredDim()) {
      return refuse(op, refusal,
                    "do not support adding two pointer states that have "
                    "different non-continuous dimension");
    }
  }

  SmallVector<OpFoldResult> lhsOffsets = lhsState.offsetsOf();
  SmallVector<OpFoldResult> rhsOffsets = rhsState.offsetsOf();
  baseOffset = addBaseOffsets(lhsState.baseOffset, rhsState.baseOffset, loc,
                              builder);

  for (uint64_t i = 0; i < lhsState.getRank(); i++) {
    if (lhsState.dimIsStructured(i) && rhsState.dimIsStructured(i)) {
      auto newOffset =
          addOFRs(lhsOffsets[i], rhsOffsets[i], loc, builder);
      offsets.push_back(newOffset);
      auto newStride = addOFRs(lhsState.axes[i].stride, rhsState.axes[i].stride,
                               loc, builder);
      strides.push_back(newStride);
    } else if (mergeDimWithUnstructured(lhsState, rhsState, lhsOffsets, i,
                                        offsets, strides,
                                        isAnalysisingUnstructured, op, builder,
                                        refusal)
                   .failed()) {
      return failure();
    }

    sizes.push_back(lhsState.axes[i].size);
  }

  // A WRAP ON THE SUM SWALLOWS EVERY AXIS, so the only thing that can join it
  // is a term that lands OUTSIDE -- a scalar, which rides base_offset. Anything
  // with an axis of its own would have to go inside a modulo it was not written
  // under.
  if (lhsState.flatShape || rhsState.flatShape) {
    if (lhsState.flatShape && rhsState.flatShape) {
      return refuse(op, refusal,
                    "do not support adding two states that both wrap the sum");
    }
    const PtrState &flat = lhsState.flatShape ? lhsState : rhsState;
    const PtrState &other = lhsState.flatShape ? rhsState : lhsState;
    for (uint64_t i = 0; i < other.getRank(); i++) {
      if (!hasConstZero(other.axes[i].offset) ||
          !hasConstZero(other.axes[i].stride)) {
        return refuse(
            op, refusal,
            "do not support adding an axis term to a state that wraps the sum");
      }
    }
    flatShape = flat.flatShape;
  }

  // ONE WRAP PER AXIS, AND THE AXES ARE INDEPENDENT. `shape` has a slot per
  // axis and each says `(off_d + p_d*stride_d) mod W_d`, so two states wrapping
  // DIFFERENT axes merge axis by axis. Only two moduli on the SAME axis have no
  // answer -- and this used to refuse the pair outright, one `hasModulo()`
  // above a loop that was already per-axis.
  auto indexTy = IndexType::get(op->getContext());
  auto index0 = IntegerAttr::get(indexTy, APInt(64, 0));
  for (uint64_t i = 0; i < lhsState.getRank(); i++) {
    if (!lhsState.dimIsStructured(i) || !rhsState.dimIsStructured(i)) {
      // Shape is always 0 for non-structured dimension.
      shape.push_back(index0);
      continue;
    }

    bool lhsWraps = lhsState.dimHasModulo(i);
    bool rhsWraps = rhsState.dimHasModulo(i);
    if (lhsWraps && rhsWraps) {
      return refuse(op, refusal, "do not support two moduli on one axis");
    }
    if (!lhsWraps && !rhsWraps) {
      shape.push_back(index0);
      continue;
    }

    PtrState const *wrapped = lhsWraps ? &lhsState : &rhsState;
    PtrState const *other = lhsWraps ? &rhsState : &lhsState;
    if (hasConstZero(other->axes[i].offset) &&
        hasConstZero(other->axes[i].stride)) {
      shape.push_back(wrapped->axes[i].shape);
    } else {
      return refuse(op, refusal,
                    "do not support adding to operand with modulo");
    }
  }


  assembleAxes(*this, lhsState, rhsState, offsets, sizes, strides, shape);
  return success();
}

void PtrState::dump() const {
  llvm::dbgs() << "PtrState: ";
  if (source) {
    llvm::dbgs() << "source: " << source << "\n";
  }
  if (scalar) {
    llvm::dbgs() << "scalar: " << scalar << "\n";
  }

  llvm::dbgs() << "offsets:\n";
  llvm::interleave(offsetsOf(), llvm::dbgs(), "\n");
  llvm::dbgs() << "\nstrides:\n";
  llvm::interleave(stridesOf(), llvm::dbgs(), "\n");
  llvm::dbgs() << "\nsizes:\n";
  llvm::interleave(sizesOf(), llvm::dbgs(), "\n");
  llvm::dbgs() << "\nshape:\n";
  llvm::interleave(shapeOf(), llvm::dbgs(), "\n");
  if (flatShape)
    llvm::dbgs() << "\nflat shape: " << flatShape;
  llvm::dbgs() << "\norder:\n";
  llvm::interleave(order, llvm::dbgs(), "\n");
  if (isStructured()) {
    llvm::dbgs() << "structured\n";
  } else {
    for (int i = 0; i < getRank(); i++) {
      llvm::dbgs() << "dim " << i;
      if (dimIsStructured(i))
        llvm::dbgs() << " structured\n";
      else
        llvm::dbgs() << " not strucuted\n";
    }
  }

  llvm::dbgs() << "\n";
}

LogicalResult PtrState::mulState(const PtrState &lhsIn, const PtrState &rhsIn,
                                 bool isAnalysisingUnstructured, Operation *op,
                                 OpBuilder &builder, Refusal *refusal) {
  assert(isEmpty());
  PtrState lhsState, rhsState;
  if (alignForMerge(lhsIn, rhsIn, lhsState, rhsState, op, builder, refusal)
          .failed())
    return failure();
  // BUILT COLUMN BY COLUMN, ASSEMBLED ONCE. The wrap is decided in a second
  // pass over the axes, so the four cannot be filled axis at a time.
  SmallVector<OpFoldResult> offsets, sizes, strides, shape;
  assert(lhsState.getRank() == rhsState.getRank());

  auto loc = op->getLoc();

  // neither lhs nor rhs should have source, since multiplying base pointer
  // does not make sense
  if (lhsState.source && rhsState.source) {
    return refuse(op, refusal, "do not support multiplying base pointers");
  }

  // currently do not support both tensors are effectively non-scalar
  if (!lhsState.scalar && !rhsState.scalar) {
    return refuse(op, refusal,
                  "only support multiplying pointer states when one of them "
                  "represent a scalar");
  }

  PtrState const *lhs = &lhsState;
  PtrState const *rhs = &rhsState;

  if (!rhs->scalar && lhs->scalar) {
    std::swap(lhs, rhs);
  }

  if (lhsState.scalar && rhsState.scalar) {
    scalar =
        arith::MulIOp::create(builder, loc, lhsState.scalar, rhsState.scalar);
  }

  if (lhs->baseOffset)
    baseOffset = mulOFRs(lhs->baseOffset, rhs->scalar, loc, builder);
  // `(x mod W) * a == (x*a) mod (W*a)`, the identity the wrap slot already
  // uses.
  if (lhs->flatShape)
    flatShape = mulOFRs(lhs->flatShape, rhs->scalar, loc, builder);

  auto indexTy = IndexType::get(op->getContext());
  auto index0 = IntegerAttr::get(indexTy, APInt(64, 0));
  for (uint64_t i = 0; i < lhs->axes.size(); i++) {
    if (lhs->dimIsStructured(i)) {
      OpFoldResult newOffset =
          mulOFRs(lhs->axes[i].offset, rhs->scalar, loc, builder);
      offsets.push_back(newOffset);
      OpFoldResult newStride =
          mulOFRs(lhs->axes[i].stride, rhs->scalar, loc, builder);
      strides.push_back(newStride);
      OpFoldResult newShape =
          mulOFRs(lhs->axes[i].shape, rhs->scalar, loc, builder);
      shape.push_back(newShape);
    } else {
      assert(!lhs->dimHasModulo(i) &&
             "should not have non-structured dimension with modulo");
      if (isAnalysisingUnstructured) {
        // Keep offsets as is for unstructured dimension.
        // The address calculation will be done later in structured to
        // memref pass.
        offsets.push_back(lhs->axes[i].offset);
        // Mul the scalar to stride.
        OpFoldResult newStride =
            mulOFRs(lhs->axes[i].stride, rhs->scalar, loc, builder);
        strides.push_back(newStride);
      } else {
        // Just propagate the unstructured offset to the result to track the
        // unstructured dimension. The real address calculation will be done
        // later in the PtrAnalysis::visitOperandAddptr.
        OpFoldResult newOffset = lhs->axes[i].offset;
        offsets.push_back(newOffset);
        // Mul the scalar to stride.
        OpFoldResult newStride = lhs->axes[i].stride;
        strides.push_back(newStride);
      }
      // Shape is always 0 for non-structured dimension.
      shape.push_back(index0);
    }
    sizes.push_back(lhs->axes[i].size);
  }

  // AN INVARIANT GUARD, NOT A CAPABILITY BOUNDARY -- and saying which is the
  // whole content of this. Everything above scales by `rhs->scalar`, which is
  // the value BEFORE any wrap of its own; a state that carries both is
  // inconsistent, and scaling by it drops the modulo silently.
  //
  //     measured   `r * (splat(a) % 5)` with this removed gives
  //                `strides: [%arg2]` -- the stride is `a`, not `a % 5`.
  //
  // THE INVARIANT IS THAT THE TWO NEVER MEET. `scalar` is set at five places
  // (a scalar operand, a splat, a const splat, addState and mulState when BOTH
  // sides have one, and reconcileLoopPtrState at rank 0), and every one of them
  // leaves a state that is rank 0 or has every stride at a constant 0. A wrap
  // needs an axis that CONTRIBUTES, and visitOperandRemAsWrap folds a modulo
  // that reaches no axis into the value instead of parking it -- which is what
  // closed the one route that did reach here.
  //
  //     measured   0 over the lit suite and the kernels of
  //                pytorchsim-triton-opt (312 and 430 on 2026-09-02), with a
  //                control: reverting that fold makes the probe fire above.
  //
  // So this is kept as the guard for a state nobody should build, not as a
  // shape to teach. If it fires, the bug is upstream of here.
  if (rhs->hasModulo()) {
    return refuse(op, refusal,
                  "multiplying by a state that carries a modulo -- its scalar "
                  "is the value before the wrap");
  }


  assembleAxes(*this, lhsState, rhsState, offsets, sizes, strides, shape);
  return success();
}

LogicalResult PtrState::mergeUnstructuredState(const PtrState &other,
                                                 Operation *op,
                                                 Refusal *refusal) {
  // A GATHER INDEX IS ONE VALUE PER ELEMENT OF THE GATHERED AXIS, and a split
  // axis has no single such count -- the values are data, so they cannot be
  // decomposed the way an affine walk can. A stepped axis meeting a gather is
  // therefore a demotion, not a split.
  // A ROW CUT IS THE EXCEPTION: there the index is one value per element of
  // the OUTER state axis, which is a count -- and both passes cut alike.
  bool rowCut = false;
  for (int32_t t = 0; t < tensorRank(); t++)
    rowCut |= rowIndexType(*this, t).has_value();
  if (!(rowCut && split == other.split))
    for (auto n : llvm::concat<const int32_t>(split, other.split))
      if (n > 1) {
        return refuse(op, refusal, "a split axis cannot carry a gather index");
      }
  // A STEP IS THE SAME REFUSAL. `x % W` and `x // K` off one value reach the
  // address as two terms, and when the `//` half is structured the `%` half is
  // what gathers -- so the merge happens HERE and not at an add. Letting it
  // through drops the gathered term and the address is silently short one.
  if (hasStep() || other.hasStep()) {
    return refuse(op, refusal, "a stepped axis cannot carry a gather index");
  }
  if (isStructured() || other.isStructured()) {
    return refuse(op, refusal,
                  "Expect merging pointer states both of which are "
                  "unstructured, but got structured state");
  }
  if (other.getNonStructuredDim() != getNonStructuredDim()) {
    return refuse(op, refusal,
                  "do not support merging pointer states with different "
                  "non-structured dimensions");
  }
  if (getRank() != other.getRank()) {
    return refuse(op, refusal,
                  "do not support merging pointer states with different ranks");
  }
  int gatherDim = other.getNonStructuredDim();

  // Merge gatherDim data from other.
  axes[gatherDim].offset = other.axes[gatherDim].offset;
  axes[gatherDim].stride = other.axes[gatherDim].stride;
  axes[gatherDim].shape = other.axes[gatherDim].shape;

  return success();
}

// Every size of a state that is about to become an op is static: the analysis
// only ever builds one from a shaped type it has already read.
SmallVector<int64_t> PtrState::getStaticSizes() const {
  SmallVector<int64_t> staticSizes;
  for (size_t i = 0; i < getRank(); i++) {
    auto s = getIntAttr(axes[i].size);
    assert(s.has_value());
    staticSizes.push_back(s.value());
  }
  return staticSizes;
}

// THE BASE OFFSET RIDES THE OP'S OWN SLOT, IN BOTH CREATORS, UNCONDITIONALLY.
// It belongs to no axis -- it is what a splat adds to every element -- and by
// here there is nothing left to decide: 3500149 gave it a slot and 544a71f
// stopped it being folded onto an axis on the way.
//
// WHY IT MUST NOT BE FOLDED HERE. The only axes left to fold onto may wrap, and
// a term put inside a modulo that is a multiple of the wrap CANCELS -- a loop
// advancing a wrapped pointer then reads one address forever. The gather
// creator cannot fold either, for a different reason: the lowering overwrites
// the gather dim's offset with the index tensor.
//
// TWO PLACES UPSTREAM DO FOLD ONE, and neither contradicts this. visitOperandRem
// folds it onto the axis it is about to wrap, because a base written INSIDE the
// modulo expression belongs inside it; visitOperandExpandDims folds it onto dim
// 0 before inserting an axis, because after the insert "dim 0" names something
// else. Both fold a base that is already on that axis's side of the expression.
Value PtrState::getCarriedBaseOffset(OpBuilder &builder, Location loc) const {
  if (!baseOffset)
    return Value();
  return getValueOrCreateConstantIndexOp(builder, loc, baseOffset);
}

tts::MakeTensorPtrOp PtrState::createTTSMakeTensorPtrOp(OpBuilder &builder,
                                                        Location loc,
                                                        Type replaces) const {
  auto sizes = getStaticSizes();
  auto op = mlir::tts::MakeTensorPtrOp::create(
      builder, loc, source, sizes, stridesOf(), offsetsOf(), shapeOf(), order,
      getCarriedBaseOffset(builder, loc),
      flatShape ? ofrToIndexValue(flatShape, loc, builder) : Value(),
      triton::encodingReplacing(replaces, sizes));
  if (hasStep())
    op.setStaticStepAttr(builder.getDenseI64ArrayAttr(stepsOf()));
  LLVM_DEBUG({
    llvm::dbgs() << "creating tts::make_tensor_ptr:\n";
    op->dump();
  });

  return op;
}

// The index tensor is the gathered axis's offset, so it has to be that axis's
// SHAPE. Nothing else in the state changes -- the collapse is the whole reason
// this is a step of its own and not part of the creator below.
void PtrState::collapseGatherOffsetTo1D(OpBuilder &builder, Location loc) {
  int nonContinuousDim = getNonStructuredDim();
  Value nonContinuousOffset = cast<Value>(axes[nonContinuousDim].offset);

  auto offsetTy = cast<ShapedType>(nonContinuousOffset.getType());
  if (offsetTy.getRank() <= 1)
    return;

  SmallVector<ReassociationExprs, 4> reassociationMap(1);
  for (int i = 0; i < offsetTy.getRank(); ++i)
    reassociationMap[0].push_back(builder.getAffineDimExpr(i));

  int offsetSize = 1;
  for (int size : offsetTy.getShape())
    offsetSize *= size;

  // The index keeps the offset's layout: a slice of it when only unit axes go,
  // the reshape's inferred layout otherwise.
  Attribute enc;
  if (auto ranked = dyn_cast<RankedTensorType>(offsetTy)) {
    SmallVector<int64_t> units, wide;
    for (int64_t d = 0; d < ranked.getRank(); d++)
      (ranked.getDimSize(d) == 1 ? units : wide).push_back(d);
    if (wide.size() <= 1) {
      if (wide.empty())
        units.pop_back();
      enc = triton::sliceEncoding(ranked.getEncoding(), units);
    } else {
      enc = triton::reshapeEncoding(ranked.getShape(), ranked.getEncoding(), {offsetSize});
    }
  }
  auto collapseTy =
      RankedTensorType::get({offsetSize}, offsetTy.getElementType(), enc);
  axes[nonContinuousDim].offset =
      tensor::CollapseShapeOp::create(builder, loc, collapseTy,
                                      nonContinuousOffset, reassociationMap)
          .getResult();
}

tts::MakeGatherScatterTensorPtrOp
PtrState::createTTSMakeGatherScatterTensorPtrOp(OpBuilder &builder,
                                                Location loc) const {
  // The gather pointer has no flat_shape slot, and dropping one silently is
  // what this whole slot exists to stop. Callers check before they get here.
  assert(!flatShape && "a sum wrap cannot ride a gather pointer");
  int nonContinuousDim = getNonStructuredDim();

  Value nonContinuousOffset = cast<Value>(axes[nonContinuousDim].offset);
  assert(cast<ShapedType>(nonContinuousOffset.getType()).getRank() <= 1 &&
         "collapseGatherOffsetTo1D has to run before this");

  // Generate tts::make_gather_scatter_tensor_ptr.
  auto op = mlir::tts::MakeGatherScatterTensorPtrOp::create(
      builder, loc, source, nonContinuousOffset, nonContinuousDim,
      getStaticSizes(), stridesOf(), offsetsOf(), shapeOf(),
      getCarriedBaseOffset(builder, loc));
  LLVM_DEBUG({
    llvm::dbgs() << "creating tts::make_gather_scatter_tensor_ptr:\n";
    op->dump();
  });

  return op;
}

// A PARKED INDEX IS AN IR VALUE AND CARRIES ITS OWN BASE. Every term in a
// state's baseOffset was found while visiting the very value being parked, so
// leaving it in the slot adds it a second time -- once inside the index, once
// beside it.
static void dropBaseOffsetTheIndexAlreadyCarries(PtrState &state) {
  state.baseOffset = OpFoldResult();
}

// One side wraps, the other gathers. A wrap ON THE AXIS ABOUT TO BE GATHERED
// has to be parked: that axis's `%` can only live as arithmetic inside the
// index tensor. A wrap on any other axis has a slot of its own on the pointer
// -- leaving it alone is what lets `addState` carry it there.
static LogicalResult parkWrapOnTheGatheredAxis(PtrState &lhsState,
                                               PtrState &rhsState, Value lhs,
                                               Value rhs, bool enableGS) {
  PtrState *wrapped;
  Value operand;
  if (!lhsState.isStructured() && rhsState.hasModulo()) {
    wrapped = &rhsState;
    operand = rhs;
  } else if (lhsState.hasModulo() && !rhsState.isStructured()) {
    wrapped = &lhsState;
    operand = lhs;
  } else {
    return success();
  }
  // THE TWO SIDES NUMBER THEIR AXES APART UNTIL addState ALIGNS THEM: a side
  // that split a stepped axis (`4 * (y // 64)`) has one state axis more than
  // the other, so the gathered axis is found by its TENSOR axis, not its index.
  const PtrState &gathering = (wrapped == &rhsState ? lhsState : rhsState);
  int unstructured = 0;
  for (int32_t i = 0; i < gathering.getRank(); i++)
    unstructured += gathering.dimIsStructured(i) ? 0 : 1;
  if (unstructured != 1)
    return failure();
  int gatherDim = gathering.getNonStructuredDim();
  int32_t tensorAxis = -1;
  for (int32_t t = 0; t < gathering.tensorRank(); t++) {
    auto [b, e] = gathering.axisRange(t);
    if (gatherDim >= b && gatherDim < e)
      tensorAxis = t;
  }
  if (tensorAxis < 0)
    return failure();
  // A GATHER ON ONE HALF OF A CUT IS A ROW CUT, and the wrap is cut into the
  // same rows when the two are aligned -- parking it would gather per element.
  if (rowIndexType(gathering, tensorAxis))
    return success();
  auto [wb, we] = wrapped->axisRange(tensorAxis);
  bool wraps = false;
  for (int32_t k = wb; k < we; k++)
    wraps |= wrapped->dimHasModulo(k);
  if (!wraps)
    return success();
  if (we != wb + 1)
    return failure();
  gatherDim = wb;
  if (!enableGS)
    return failure();
  dropBaseOffsetTheIndexAlreadyCarries(*wrapped);
  return wrapped->rebuildAsGatherScatter(operand, gatherDim);
}

// `(x op K) * scale` under a chain of shape ops, for op in div/rem. The
// MULTIPLY SITS ABOVE THE RESHAPE in what Inductor emits -- `28 * idx_h[:,
// None]` -- so both are peeled and the chain is compared op for op later.
namespace {
struct ScaledDivRem {
  Value x;
  int64_t k = 0, scale = 1;
  bool isRem = false, isSigned = false;
  SmallVector<Operation *> shape;   // outermost first
};
}  // namespace

static bool isShapeOp(Operation *op) {
  return isa_and_nonnull<triton::ExpandDimsOp, triton::BroadcastOp,
                         triton::ReshapeOp>(op);
}

static Value peelShapeOps(Value v, SmallVector<Operation *> &out) {
  while (auto *def = v.getDefiningOp()) {
    if (!isShapeOp(def))
      break;
    out.push_back(def);
    v = def->getOperand(0);
  }
  return v;
}

static std::optional<ScaledDivRem> peelScaledDivRem(Value v) {
  ScaledDivRem got;
  v = peelShapeOps(v, got.shape);
  if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
    for (unsigned i = 0; i < 2; i++) {
      if (auto c = getConstantIntValue(mul->getOperand(i))) {
        got.scale = *c;
        v = mul->getOperand(1 - i);
        break;
      }
    }
  }
  v = peelShapeOps(v, got.shape);
  Operation *def = v.getDefiningOp();
  if (!def)
    return std::nullopt;
  if (isa<arith::RemSIOp, arith::DivSIOp>(def))
    got.isSigned = true;
  else if (!isa<arith::RemUIOp, arith::DivUIOp>(def))
    return std::nullopt;
  got.isRem = isa<arith::RemSIOp, arith::RemUIOp>(def);
  auto k = getConstantIntValue(def->getOperand(1));
  if (!k || *k <= 0)
    return std::nullopt;
  got.k = *k;
  got.x = def->getOperand(0);
  return got;
}

// WHAT A PEELED SHAPE OP DOES, not which value it did it to: the two sides
// differ in their operands by construction and in nothing else. An OUTER SUM
// -- `(i % K)[:, None] + (i // K)[None, :] * K` -- passes every other test.
static bool sameShapeChain(ArrayRef<Operation *> a, ArrayRef<Operation *> b) {
  if (a.size() != b.size())
    return false;
  for (auto [x, y] : llvm::zip(a, b)) {
    if (x->getName() != y->getName() ||
        x->getResult(0).getType() != y->getResult(0).getType() ||
        x->getAttrDictionary() != y->getAttrDictionary())
      return false;
  }
  return true;
}

// `(x / K) * K + (x % K)` is `x`, so the sum is the index the pair decomposed.
// THE SIGNEDNESS TRAVELS: the identity holds within signed and within
// unsigned, not across -- remsi is negative where divui reads huge.
static Value reflattenDivRem(arith::AddIOp addOp, OpBuilder &builder) {
  auto a = peelScaledDivRem(addOp.getLhs());
  auto b = peelScaledDivRem(addOp.getRhs());
  if (!a || !b || a->isRem == b->isRem)
    return nullptr;
  const ScaledDivRem &rem = a->isRem ? *a : *b;
  const ScaledDivRem &div = a->isRem ? *b : *a;
  if (rem.x != div.x || rem.k != div.k || rem.isSigned != div.isSigned)
    return nullptr;
  if (div.scale != rem.k * rem.scale)
    return nullptr;
  if (!sameShapeChain(rem.shape, div.shape))
    return nullptr;

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(addOp);
  Location loc = addOp.getLoc();
  Value flat = rem.x;
  if (rem.scale != 1) {
    Type ty = flat.getType();
    TypedAttr scale =
        builder.getIntegerAttr(getElementTypeOrSelf(ty), rem.scale);
    if (auto shaped = dyn_cast<ShapedType>(ty))
      scale = SplatElementsAttr::get(shaped, scale);
    Value c = arith::ConstantOp::create(builder, loc, scale).getResult();
    flat = arith::MulIOp::create(builder, loc, flat, c).getResult();
  }
  for (Operation *sh : llvm::reverse(rem.shape)) {
    Operation *clone = builder.clone(*sh);
    clone->setOperand(0, flat);
    flat = clone->getResult(0);
  }
  return flat;
}

LogicalResult PtrAnalysis::visitOperandAdd(arith::AddIOp addOp, PtrState &state,
                                           const Location loc,
                                           OpBuilder &builder) {
  if (Value flat = reflattenDivRem(addOp, builder)) {
    demotionCounts.reflattenedDivRem++;
    return visitOperand(flat, state, loc, builder);
  }

  PtrState lhsState;
  if (visitOperand(addOp.getLhs(), lhsState, loc, builder).failed()) {
    return failure();
  }

  PtrState rhsState;
  if (visitOperand(addOp.getRhs(), rhsState, loc, builder).failed()) {
    return failure();
  }

  if (parkWrapOnTheGatheredAxis(lhsState, rhsState, addOp.getLhs(),
                                addOp.getRhs(),
                                enableMakeGatherScatterTensorPtr)
          .failed())
    return failure();
  if (isAnalysisingUnstructured) {
    assert(enableMakeGatherScatterTensorPtr &&
           "isAnalysisingUnstructured should not be true when "
           "enableMakeGatherScatterTensorPtr is false");
  }
  return state.addState(lhsState, rhsState, isAnalysisingUnstructured, addOp,
                        builder, &mergeRefusal);
}

LogicalResult PtrAnalysis::visitOperandMul(arith::MulIOp mulOp, PtrState &state,
                                           const Location loc,
                                           OpBuilder &builder) {
  PtrState lhsState;
  if (visitOperand(mulOp.getLhs(), lhsState, loc, builder).failed()) {
    return failure();
  }

  PtrState rhsState;
  if (visitOperand(mulOp.getRhs(), rhsState, loc, builder).failed()) {
    return failure();
  }

  if (parkWrapOnTheGatheredAxis(lhsState, rhsState, mulOp.getLhs(),
                                mulOp.getRhs(),
                                enableMakeGatherScatterTensorPtr)
          .failed())
    return failure();

  if (isAnalysisingUnstructured) {
    assert(enableMakeGatherScatterTensorPtr &&
           "isAnalysisingUnstructured should not be true when "
           "enableMakeGatherScatterTensorPtr is false");
  }
  return state.mulState(lhsState, rhsState, isAnalysisingUnstructured, mulOp,
                        builder, &mergeRefusal);
}

// Every term seen so far is inside the wrap -- `%` takes the whole expression
// built up to here -- so a base offset goes onto the axis that receives the
// modulus before the modulus is written.
// A `%` ON A STRUCTURED AXIS IS A WRAP WITH A SLOT OF ITS OWN, and both passes
// read it that way. The unstructured pass parks the whole `%` as one more index
// term only when that reading fails -- claiming a structured axis would leave
// TWO axes unstructured, which mergeUnstructuredState refuses.
// Through the shape ops AND the width casts to the value that STATES
// something: what this asks is an index identity, and a zext of an index is
// the same index.
static Value peelThru(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    if (isShapeOp(def) || isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(def))
      v = def->getOperand(0);
    else
      break;
  }
  return v;
}

static std::optional<unsigned> rowAxisThrough(Operation *op, unsigned d);

using Axes = SmallVector<std::optional<unsigned>>;

using Facts = llvm::DenseMap<std::pair<Value, int>, int64_t>;

static unsigned rankOf(Value v) {
  auto shaped = dyn_cast<RankedTensorType>(v.getType());
  return shaped ? shaped.getRank() : 0;
}

// peelThru that takes `axes`, those of `v`, along to the value reached.
static Value peelThru(Value v, Axes &axes) {
  while (Operation *def = v.getDefiningOp()) {
    if (!isShapeOp(def) && !isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(def))
      break;
    v = def->getOperand(0);
    Axes inner;
    for (unsigned d = 0; d < rankOf(v); d++) {
      auto at = rowAxisThrough(def, d);
      inner.push_back(at ? axes[*at] : std::nullopt);
    }
    axes = std::move(inner);
  }
  return v;
}

// The key of `v`'s facts: one value read along two axes, as an arange of rows and columns, is two indices.
static std::optional<std::pair<Value, int>> factKey(Value v, const Axes &axes) {
  std::optional<unsigned> sole;
  unsigned longAxes = 0;
  for (unsigned d = 0; d < rankOf(v); d++)
    if (cast<RankedTensorType>(v.getType()).getDimSize(d) != 1) {
      sole = d;
      longAxes++;
    }
  if (longAxes != 1)
    return std::make_pair(v, -1);
  if (!axes[*sole])
    return std::nullopt;
  return std::make_pair(v, int(*axes[*sole]));
}

static Axes ownAxes(Value v) {
  Axes axes;
  for (unsigned d = 0; d < rankOf(v); d++)
    axes.push_back(d);
  return axes;
}

// `{(value, axis): B}` for every `value < B` this mask asserts, `and` included. A BOUND
// ON A QUOTIENT IS ONE ON THE DIVIDEND -- `(x // K) < c` is `x < c*K` for
// positive c and K -- so the walk peels the divisions it is written over.
static void maskBounds(Value mask, Axes axes, Facts &out, unsigned depth = 0) {
  if (depth > 8)
    return;
  Operation *def = peelThru(mask, axes).getDefiningOp();
  if (!def)
    return;
  if (isa<arith::AndIOp>(def)) {
    for (Value o : def->getOperands())
      maskBounds(o, axes, out, depth + 1);
    return;
  }
  auto cmp = dyn_cast<arith::CmpIOp>(def);
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt)
    return;
  auto b = getConstantIntValue(cmp.getRhs());
  Value v = peelThru(cmp.getLhs(), axes);
  for (unsigned i = 0; b && i < 8; i++) {
    if (auto key = factKey(v, axes)) {
      auto [it, made] = out.insert({*key, *b});
      it->second = std::min(it->second, *b);
    }
    auto div = v.getDefiningOp<arith::DivSIOp>();
    if (!div || *b <= 0)
      break;
    auto k = getConstantIntValue(div.getRhs());
    if (!k || *k <= 0)
      break;
    b = *b * *k;
    v = peelThru(div.getLhs(), axes);
  }
}

// `a < B` gives `a // K < ceil(B / K)`, for as many divisions as chain.
static void carryThroughDiv(Facts &bound, Operation *scope) {
  for (unsigned round = 0; round < 4; round++) {
    scope->walk([&](Operation *op) {
      if (!isa<arith::DivSIOp, arith::DivUIOp>(op))
        return;
      auto k = getConstantIntValue(op->getOperand(1));
      if (!k || *k <= 0)
        return;
      Value src = peelThru(op->getOperand(0));
      SmallVector<std::pair<int, int64_t>> of;
      for (auto &[key, most] : bound)
        if (key.first == src)
          of.push_back({key.second, (most + *k - 1) / *k});
      for (auto [axis, got] : of) {
        auto [it, made] = bound.insert({{op->getResult(0), axis}, got});
        it->second = std::min(it->second, got);
      }
    });
  }
}

// Every value `op` carries `value` into, or nullopt if it cannot be crossed.
// scf.for binds init operands[3+j], block args[1+j] and results[j] at one j, and
// its yield's operands[j] to the same two; a branch's yield binds results[j]. A
// loop's bound is read by the loop itself. Any other region is crossed only when
// it holds no access of its own.
static std::optional<SmallVector<Value>> forwardsInto(Operation *op,
                                                      Value value) {
  SmallVector<Value> out;
  if (auto forOp = dyn_cast<scf::ForOp>(op)) {
    if (llvm::is_contained(op->getOperands().take_front(forOp.getNumControlOperands()), value))
      return std::nullopt;
    for (auto [j, init] : llvm::enumerate(forOp.getInitArgs()))
      if (init == value) {
        out.push_back(forOp.getRegionIterArgs()[j]);
        out.push_back(forOp.getResult(j));
      }
    return out;
  }
  if (op->hasTrait<OpTrait::IsTerminator>()) {
    Operation *parent = op->getParentOp();
    auto forOp = dyn_cast<scf::ForOp>(parent);
    if (!forOp && !isa<scf::IfOp>(parent))
      return std::nullopt;
    for (auto [j, handedOn] : llvm::enumerate(op->getOperands()))
      if (handedOn == value) {
        if (forOp)
          out.push_back(forOp.getRegionIterArgs()[j]);
        out.push_back(parent->getResult(j));
      }
    return out;
  }
  for (Region &r : op->getRegions()) {
    bool hasAccess = false;
    r.walk([&](Operation *i) {
      if (isa<triton::LoadOp, triton::StoreOp>(i))
        hasAccess = true;
    });
    if (hasAccess)
      return std::nullopt;
  }
  for (Value r : op->getResults())
    out.push_back(r);
  return out;
}

// Every tt.load/tt.store that reads `value`, or nullopt if not knowable. NOT A
// SHORTER LIST: the caller asks whether EVERY reader bounds the modulo, and a
// missing one is the reader that answers no.
static std::optional<SmallVector<Operation *>> accessesOf(Value value) {
  llvm::SmallPtrSet<Value, 16> seen{value};
  SmallVector<Value> front{value};
  SmallVector<Operation *> out;
  for (unsigned depth = 0; !front.empty(); depth++) {
    if (depth > 40)
      return std::nullopt;
    SmallVector<Value> next;
    for (Value v : front)
      for (Operation *user : v.getUsers()) {
        if (isa<triton::LoadOp, triton::StoreOp>(user)) {
          out.push_back(user);
          continue;
        }
        auto fwd = forwardsInto(user, v);
        if (!fwd)
          return std::nullopt;
        for (Value r : *fwd)
          if (seen.insert(r).second)
            next.push_back(r);
      }
    front = std::move(next);
  }
  return out;
}

// The axis of `access` that each axis of `v` lands on, followed there through the ops that keep each row its own.
static Axes axesIn(Value v, Operation *access) {
  Axes out;
  for (unsigned d = 0; d < rankOf(v); d++) {
    llvm::DenseSet<std::pair<Value, unsigned>> seen{{v, d}};
    SmallVector<std::pair<Value, unsigned>> front{{v, d}};
    std::optional<unsigned> found;
    bool lost = false;
    while (!front.empty() && !lost) {
      auto [x, axis] = front.pop_back_val();
      for (Operation *user : x.getUsers()) {
        if (isa<triton::LoadOp, triton::StoreOp>(user)) {
          if (user == access) {
            lost |= found && *found != axis;
            found = axis;
          }
          continue;
        }
        auto fwd = forwardsInto(user, x);
        bool handedOn = isa<scf::ForOp>(user) || user->hasTrait<OpTrait::IsTerminator>();
        auto at = handedOn ? std::optional<unsigned>(axis) : rowAxisThrough(user, axis);
        if (!fwd || !at) {
          lost = true;
          break;
        }
        for (Value r : *fwd)
          if (seen.insert({r, *at}).second)
            front.push_back({r, *at});
      }
    }
    out.push_back(lost ? std::nullopt : found);
  }
  return out;
}

// `x % W` is `x` where the mask of EVERY access that reads it says `x < W`.
// A MASKED-OFF POSITION IS ONE THE ACCESS DOES NOT TOUCH, so its address never
// had to be in range; leaving the modulo standing ends the structured walk and
// the access becomes a gather over an index it did not need.
// `x % W` IS `x` WHERE EVERY ACCESS THAT READS IT IS MASKED TO `x < W`, so the
// remainder is dropped before the analysis rather than read through: leaving
// the op standing feeds it to everyone ELSE who reads it, and a modulo the
// structured walk cannot take makes the access a gather over an index it did
// not need. What a masked-off position addresses is the backend's to place.
static Value remainderUnderMasks(Operation *remOp);

// A load whose rows past W only dropped rows read: `axis` of its result runs along the dividend,
// and `lift` takes a tensor shaped like the dividend to its pointer's shape and layout.
struct DeadRowsLoad {
  triton::LoadOp load;
  unsigned axis;
  SmallVector<Operation *> lift;
};
static std::optional<SmallVector<DeadRowsLoad>> wrapOnlyDroppedRowsSee(Operation *remOp);
static void boundToLiveRows(Operation *remOp, ArrayRef<DeadRowsLoad> loads);

// The least value `mask` leaves each index it compares, by the comparisons it is a conjunction of.
static void maskFloors(Value mask, Axes axes, Facts &out) {
  Operation *def = peelThru(mask, axes).getDefiningOp();
  if (isa_and_nonnull<arith::AndIOp>(def)) {
    for (Value o : def->getOperands())
      maskFloors(o, axes, out);
    return;
  }
  auto cmp = dyn_cast_or_null<arith::CmpIOp>(def);
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::sge)
    return;
  if (auto least = getConstantIntValue(cmp.getRhs())) {
    Value v = peelThru(cmp.getLhs(), axes);
    if (auto key = factKey(v, axes)) {
      auto [it, made] = out.insert({*key, *least});
      it->second = std::max(it->second, *least);
    }
  }
}

// The greatest F known with `F <= v`, by the floors `floor` states of the values it is computed from.
static std::optional<int64_t> floorOf(Value v, Axes axes, const Facts &floor) {
  v = peelThru(v, axes);
  if (auto key = factKey(v, axes))
    if (auto it = floor.find(*key); it != floor.end())
      return it->second;
  if (auto c = getConstantIntValue(v))
    return *c;
  Operation *def = v.getDefiningOp();
  if (auto range = dyn_cast_or_null<triton::MakeRangeOp>(def))
    return range.getStart();
  if (isa_and_nonnull<triton::GetProgramIdOp>(def))
    return 0;
  if (auto splat = dyn_cast_or_null<triton::SplatOp>(def))
    return floorOf(splat.getSrc(), {}, floor);
  if (!isa_and_nonnull<arith::AddIOp, arith::MulIOp, arith::DivSIOp>(def))
    return std::nullopt;
  auto l = floorOf(def->getOperand(0), axes, floor), r = floorOf(def->getOperand(1), axes, floor);
  if (!l || !r)
    return std::nullopt;
  if (isa<arith::AddIOp>(def))
    return *l + *r;
  if (*l < 0 || *r < 0)
    return std::nullopt;
  if (isa<arith::MulIOp>(def))
    return *l * *r;
  auto by = getConstantIntValue(def->getOperand(1));
  return by && *by > 0 ? std::optional<int64_t>(*l / *by) : std::nullopt;
}

// `(x + c) % W` and `(x + c) / W`, c a negative multiple of W, are `x % W` and `x / W + c / W` where the masks of every
// access that reads them keep `x + c` at 0 or more, as those of a concatenation keep the index of each of its parts.
static void dropMaskedOffset(Operation *op) {
  auto w = getConstantIntValue(op->getOperand(1));
  auto sum = op->getOperand(0).getDefiningOp<arith::AddIOp>();
  if (!sum || !w || *w <= 0)
    return;
  Value x = sum.getLhs(), offset = sum.getRhs();
  if (getConstantIntValue(x))
    std::swap(x, offset);
  auto c = getConstantIntValue(offset);
  auto readers = accessesOf(op->getResult(0));
  if (!c || *c >= 0 || *c % *w || !readers || readers->empty())
    return;
  for (Operation *access : *readers) {
    auto load = dyn_cast<triton::LoadOp>(access);
    Value mask = load ? load.getMask() : cast<triton::StoreOp>(access).getMask();
    Facts floor;
    if (mask)
      maskFloors(mask, ownAxes(mask), floor);
    auto least = floorOf(x, axesIn(op->getResult(0), access), floor);
    if (!least || *least + *c < 0)
      return;
  }
  OpBuilder b(op);
  Location loc = op->getLoc();
  Value out;
  if (isa<arith::RemSIOp>(op)) {
    out = arith::RemSIOp::create(b, loc, x, op->getOperand(1));
  } else {
    TypedAttr laps = b.getIntegerAttr(getElementTypeOrSelf(x.getType()), *c / *w);
    if (auto tile = dyn_cast<ShapedType>(x.getType()))
      laps = DenseElementsAttr::get(tile, laps);
    out = arith::AddIOp::create(b, loc, arith::DivSIOp::create(b, loc, x, op->getOperand(1)),
                                arith::ConstantOp::create(b, loc, laps));
  }
  op->getResult(0).replaceAllUsesWith(out);
  op->erase();
}

void PtrAnalysis::dropMaskedModulo(Operation *scope) {
  SmallVector<Operation *> wraps;
  scope->walk([&](Operation *op) {
    if (isa<arith::RemSIOp, arith::DivSIOp>(op))
      wraps.push_back(op);
  });
  llvm::for_each(wraps, dropMaskedOffset);
  SmallVector<std::pair<Operation *, Value>> gone;
  SmallVector<std::pair<Operation *, SmallVector<DeadRowsLoad>>> bounded;
  scope->walk([&](Operation *op) {
    if (!isa<arith::RemSIOp, arith::RemUIOp>(op))
      return;
    if (Value rest = remainderUnderMasks(op))
      gone.push_back({op, rest});
    else if (auto loads = wrapOnlyDroppedRowsSee(op))
      bounded.push_back({op, std::move(*loads)});
  });
  for (auto &[op, loads] : bounded) {
    boundToLiveRows(op, loads);
    gone.push_back({op, op->getOperand(0)});
  }
  for (auto &[op, rest] : gone) {
    op->getResult(0).replaceAllUsesWith(rest);
    op->erase();
  }
}

// Whether index `v` is a multiple of `w` at every element.
static bool isMultipleOf(Value v, int64_t w) {
  v = peelThru(v);
  if (auto c = getConstantIntValue(v))
    return *c % w == 0;
  Operation *def = v.getDefiningOp();
  if (auto splat = dyn_cast_or_null<triton::SplatOp>(def))
    return isMultipleOf(splat.getSrc(), w);
  if (isa_and_nonnull<arith::AddIOp>(def))
    return isMultipleOf(def->getOperand(0), w) && isMultipleOf(def->getOperand(1), w);
  if (isa_and_nonnull<arith::MulIOp>(def))
    return isMultipleOf(def->getOperand(0), w) || isMultipleOf(def->getOperand(1), w);
  return false;
}

// The sum `v` without its terms that are multiples of `w`, null where every one is.
static Value withoutMultiplesOf(Value v, int64_t w) {
  if (isMultipleOf(v, w))
    return Value();
  auto add = v.getDefiningOp<arith::AddIOp>();
  if (!add)
    return v;
  Value lhs = withoutMultiplesOf(add.getLhs(), w), rhs = withoutMultiplesOf(add.getRhs(), w);
  if (!lhs || !rhs)
    return lhs ? lhs : rhs;
  if (lhs == add.getLhs() && rhs == add.getRhs())
    return v;
  OpBuilder b(add);
  return arith::AddIOp::create(b, add.getLoc(), lhs, rhs).getResult();
}

// The least B with `v < B` by the bounds `bound` states of the values it is a sum of.
static std::optional<int64_t> boundOf(Value v, Axes axes, const Facts &bound) {
  v = peelThru(v, axes);
  if (auto key = factKey(v, axes))
    if (auto it = bound.find(*key); it != bound.end())
      return it->second;
  if (auto c = getConstantIntValue(v))
    return *c + 1;
  Operation *def = v.getDefiningOp();
  if (auto add = dyn_cast_or_null<arith::AddIOp>(def)) {
    auto l = boundOf(add.getLhs(), axes, bound), r = boundOf(add.getRhs(), axes, bound);
    if (l && r)
      return *l + *r - 1;
  }
  if (auto mul = dyn_cast_or_null<arith::MulIOp>(def)) {
    auto l = boundOf(mul.getLhs(), axes, bound), r = boundOf(mul.getRhs(), axes, bound);
    if (l && r && *l > 0 && *r > 0)
      return (*l - 1) * (*r - 1) + 1;
  }
  return std::nullopt;
}

// What `x % W` is where the masks of its readers bound x, or x but for its terms that are multiples of W (the batch's,
// in a bmm's epilogue), below W, that rest then at 0 or more: that x; null where they do not.
static Value remainderUnderMasks(Operation *remOp) {
  const bool dbg = ::getenv("TS_MODDBG") != nullptr;
  auto say = [&](const char *why) {
    if (dbg)
      llvm::errs() << "[modid] no: " << why << "\n";
    return Value();
  };
  auto w = getConstantIntValue(remOp->getOperand(1));
  if (!w || *w <= 0)
    return say("modulus not a positive constant");
  auto readers = accessesOf(remOp->getResult(0));
  if (!readers)
    return say("readers not knowable");
  if (readers->empty())
    return say("no reader");
  Operation *scope = remOp->getParentOfType<triton::FuncOp>();
  if (!scope)
    return say("no enclosing tt.func");
  Value rest = withoutMultiplesOf(remOp->getOperand(0), *w);
  if (!rest)
    return say("the dividend is a multiple of the modulus");
  for (Operation *access : *readers) {
    Value mask;
    if (auto load = dyn_cast<triton::LoadOp>(access))
      mask = load.getMask();
    else
      mask = cast<triton::StoreOp>(access).getMask();
    if (!mask)
      return say("a reader has no mask");
    Facts bound;
    maskBounds(mask, ownAxes(mask), bound);
    carryThroughDiv(bound, scope);
    Axes axes = axesIn(remOp->getResult(0), access);
    auto most = boundOf(rest, axes, bound);
    if (!most)
      return say("the mask bounds nothing about the dividend");
    if (*most > *w) {
      if (dbg)
        llvm::errs() << "[modid] no: bound " << *most << " > W " << *w
                     << "\n";
      return Value();
    }
    if (rest != remOp->getOperand(0)) {
      Facts floor;
      maskFloors(mask, ownAxes(mask), floor);
      auto least = floorOf(rest, axes, floor);
      if (!least || *least < 0)
        return say("the rest may be below 0");
    }
  }
  if (dbg)
    llvm::errs() << "[modid] YES, W=" << *w << "\n";
  return rest;
}

// `x % W` read by a load masked on another axis only (an mm template's `rm % M`, its rows bounded by
// the store) is still `x` wherever a value is kept: the load's rows along `x` reach, through ops that
// keep each row its own, only stores and selects masked to `x < W` on that axis. Rows past W read what is
// dropped, so the load reads `x` under `x < W` instead and its address is a stride again.

// The one axis of `t` longer than 1.
static std::optional<unsigned> soleAxis(Type t) {
  auto rt = dyn_cast<RankedTensorType>(t);
  if (!rt)
    return std::nullopt;
  std::optional<unsigned> axis;
  for (auto [i, n] : llvm::enumerate(rt.getShape()))
    if (n != 1) {
      if (axis)
        return std::nullopt;
      axis = i;
    }
  return axis;
}

static bool isRowShapeOp(Operation *op) {
  return isa<triton::ExpandDimsOp, triton::BroadcastOp, triton::TransOp,
             triton::gpu::ConvertLayoutOp, arith::ExtSIOp, arith::ExtUIOp,
             arith::TruncIOp>(op);
}

// Where axis `d` of `op`'s operand lands in its one result, for an op that keeps every element in
// its row along `d`.
static std::optional<unsigned> rowAxisThrough(Operation *op, unsigned d) {
  if (op->getNumResults() != 1)
    return std::nullopt;
  if (auto e = dyn_cast<triton::ExpandDimsOp>(op))
    return d + (e.getAxis() <= d ? 1 : 0);
  if (auto t = dyn_cast<triton::TransOp>(op)) {
    for (auto [i, o] : llvm::enumerate(t.getOrder()))
      if (o == (int32_t)d)
        return i;
    return std::nullopt;
  }
  if (isRowShapeOp(op) || op->hasTrait<OpTrait::Elementwise>())
    return d;
  return std::nullopt;
}

// The index tensor `v` is built from through row-keeping shape ops, and the axis it runs along in `v`.
static std::optional<std::pair<Value, unsigned>> indexAndAxis(Value v) {
  SmallVector<Operation *> path;
  while (Operation *def = v.getDefiningOp()) {
    if (!isRowShapeOp(def))
      break;
    path.push_back(def);
    v = def->getOperand(0);
  }
  auto d = soleAxis(v.getType());
  for (Operation *op : llvm::reverse(path))
    if (d)
      d = rowAxisThrough(op, *d);
  if (!d)
    return std::nullopt;
  return std::make_pair(v, *d);
}

// Whether two index tensors hold the same values: layout assignment copies an index once per layout
// it is read in, so the store's `rm` is the same ops as the load's, not the same value.
static bool sameIndex(Value a, Value b, unsigned depth = 0) {
  while (auto c = a.getDefiningOp<triton::gpu::ConvertLayoutOp>())
    a = c.getSrc();
  while (auto c = b.getDefiningOp<triton::gpu::ConvertLayoutOp>())
    b = c.getSrc();
  if (a == b)
    return true;
  auto ta = dyn_cast<RankedTensorType>(a.getType());
  auto tb = dyn_cast<RankedTensorType>(b.getType());
  if (depth > 12 || (bool)ta != (bool)tb || (ta && ta.getShape() != tb.getShape()))
    return false;
  auto ca = getConstantIntValue(a), cb = getConstantIntValue(b);
  if (ca || cb)
    return ca && cb && *ca == *cb;
  Operation *x = a.getDefiningOp(), *y = b.getDefiningOp();
  if (!x || !y || x->getName() != y->getName() || !isPure(x) ||
      x->getNumRegions() || x->getNumResults() != 1 ||
      x->getNumOperands() != y->getNumOperands() ||
      x->getAttrDictionary() != y->getAttrDictionary())
    return false;
  for (auto [p, q] : llvm::zip(x->getOperands(), y->getOperands()))
    if (!sameIndex(p, q, depth + 1))
      return false;
  return true;
}

// Whether `mask` says `index < B` for some B <= w along `axis`, `and` included.
static bool masksAxisBelow(Value mask, Value index, unsigned axis, int64_t w,
                           unsigned depth = 0) {
  if (!mask || depth > 12)
    return false;
  // The bound's own axis, carried up through the shape ops between it and `mask`.
  SmallVector<Operation *> path;
  Value m = mask;
  while (Operation *def = m.getDefiningOp()) {
    if (!isRowShapeOp(def))
      break;
    path.push_back(def);
    m = def->getOperand(0);
  }
  auto lift = [&](unsigned d) -> std::optional<unsigned> {
    for (Operation *op : llvm::reverse(path)) {
      auto to = rowAxisThrough(op, d);
      if (!to)
        return std::nullopt;
      d = *to;
    }
    return d;
  };
  Operation *def = m.getDefiningOp();
  if (!def)
    return false;
  if (isa<arith::AndIOp>(def)) {
    for (Value o : def->getOperands()) {
      for (unsigned d = 0; d < cast<RankedTensorType>(o.getType()).getRank(); d++)
        if (lift(d) == axis && masksAxisBelow(o, index, d, w, depth + 1))
          return true;
    }
    return false;
  }
  auto cmp = dyn_cast<arith::CmpIOp>(def);
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt)
    return false;
  auto bound = getConstantIntValue(cmp.getRhs());
  auto lhs = indexAndAxis(cmp.getLhs());
  return bound && *bound <= w && lhs && lift(lhs->second) == axis &&
         sameIndex(lhs->first, index);
}

// Where axis `d` of a product's operand `no` (a, b, init) lands in the product: `indexing_maps`
// name each operand axis's iterator, the default being [..,M,K] x [..,K,N] -> [..,M,N]. Nullopt
// for the contracted axis, which every product row reads.
static std::optional<unsigned> productAxis(::pytorchsim::DotOp dot, unsigned no, unsigned d) {
  unsigned r = cast<RankedTensorType>(dot.getInit().getType()).getRank();
  auto maps = dot.getIndexingMaps();
  if (!maps) {
    if ((no == 0 && d == r - 1) || (no == 1 && d == r - 2))
      return std::nullopt;
    return d;
  }
  auto map = [&](unsigned i) { return cast<AffineMapAttr>((*maps)[i]).getValue(); };
  auto it = dyn_cast<AffineDimExpr>(map(no).getResult(d));
  if (!it)
    return std::nullopt;
  for (auto [i, e] : llvm::enumerate(map(2).getResults()))
    if (auto de = dyn_cast<AffineDimExpr>(e); de && de.getPosition() == it.getPosition())
      return i;
  return std::nullopt;
}

// Every load/store `v` reaches with the axis its index runs along there and the operand it is,
// through ops that keep each element in its row, a use `drops` accepts not followed; nullopt when it
// reaches anything else. `lift` collects, per access, the shape ops passed on the way.
struct RowReach {
  Operation *access;
  unsigned operand;
  unsigned axis;
  SmallVector<Operation *> lift;
};
static std::optional<SmallVector<RowReach>> reachesKeepingRows(
    Value v, unsigned axis, llvm::function_ref<bool(OpOperand &, unsigned)> drops = nullptr) {
  struct Item {
    Value v;
    unsigned axis;
    SmallVector<Operation *> lift;
  };
  SmallVector<Item> work{{v, axis, {}}};
  llvm::DenseSet<std::pair<Value, unsigned>> seen;
  SmallVector<RowReach> out;
  while (!work.empty()) {
    Item it = work.pop_back_val();
    if (!seen.insert({it.v, it.axis}).second)
      continue;
    for (OpOperand &use : it.v.getUses()) {
      if (drops && drops(use, it.axis))
        continue;
      Operation *user = use.getOwner();
      unsigned no = use.getOperandNumber();
      auto next = [&](Value r, unsigned d, bool shapes) {
        Item n{r, d, it.lift};
        if (shapes && isRowShapeOp(user))
          n.lift.push_back(user);
        work.push_back(std::move(n));
      };
      if (isa<triton::LoadOp, triton::StoreOp>(user)) {
        out.push_back({user, no, it.axis, it.lift});
      } else if (auto f = dyn_cast<scf::ForOp>(user)) {
        if (no < f.getNumControlOperands())
          return std::nullopt;
        unsigned j = no - f.getNumControlOperands();
        next(f.getRegionIterArgs()[j], it.axis, false);
        next(f.getResult(j), it.axis, false);
      } else if (isa<scf::YieldOp>(user)) {
        auto f = dyn_cast<scf::ForOp>(user->getParentOp());
        if (!f)
          return std::nullopt;
        next(f.getRegionIterArgs()[no], it.axis, false);
        next(f.getResult(no), it.axis, false);
      } else if (isa<tts::GetStructuredStateOp>(user)) {
        // The prepass's wrapper of a loop-carried tensor: result 0 is that tensor.
        next(user->getResult(0), it.axis, false);
      } else if (auto dot = dyn_cast<::pytorchsim::DotOp>(user)) {
        auto d = productAxis(dot, no, it.axis);
        if (!d || !dot.getResult())
          return std::nullopt;
        next(dot.getResult(), *d, false);
      } else if (auto dot = dyn_cast<triton::DotOp>(user)) {
        // A's rows and B's columns are C's; the contracted axis mixes every row.
        unsigned r = cast<RankedTensorType>(dot.getType()).getRank();
        if ((no == 0 && it.axis == r - 1) || (no == 1 && it.axis == r - 2))
          return std::nullopt;
        next(dot.getResult(), it.axis, false);
      } else if (auto red = dyn_cast<triton::ReduceOp>(user)) {
        unsigned a = red.getAxis();
        if (a == it.axis || no >= red.getNumResults())
          return std::nullopt;
        next(red.getResult()[no], it.axis - (a < it.axis ? 1 : 0), false);
      } else if (auto d = rowAxisThrough(user, it.axis)) {
        next(user->getResult(0), *d, true);
      } else {
        if (::getenv("TS_MODDBG"))
          llvm::errs() << "[modid] rows: stops at " << user->getName() << " operand " << no
                       << " axis " << it.axis << "\n";
        return std::nullopt;
      }
    }
  }
  return out;
}

static std::optional<SmallVector<DeadRowsLoad>> wrapOnlyDroppedRowsSee(Operation *remOp) {
  const bool dbg = ::getenv("TS_MODDBG") != nullptr;
  auto no = [&](const char *why) -> std::optional<SmallVector<DeadRowsLoad>> {
    if (dbg)
      llvm::errs() << "[modid] rows: no: " << why << "\n";
    return std::nullopt;
  };
  auto w = getConstantIntValue(remOp->getOperand(1));
  auto ia = indexAndAxis(remOp->getOperand(0));
  auto axis = soleAxis(remOp->getResult(0).getType());
  if (!w || *w <= 0 || !ia || !axis)
    return no("not a constant wrap of one index axis");
  auto accesses = reachesKeepingRows(remOp->getResult(0), *axis);
  if (!accesses || accesses->empty())
    return no("its readers are not all loads or stores reached row by row");
  SmallVector<DeadRowsLoad> out;
  for (RowReach &r : *accesses) {
    if (r.operand != 0)
      return no("it is read as a value or a mask, not an address");
    Value mask = isa<triton::LoadOp>(r.access) ? cast<triton::LoadOp>(r.access).getMask()
                                               : cast<triton::StoreOp>(r.access).getMask();
    if (masksAxisBelow(mask, ia->first, r.axis, *w))
      continue;
    auto load = dyn_cast<triton::LoadOp>(r.access);
    if (!load)
      return no("a store it addresses is not masked to the bound");
    if (llvm::any_of(out, [&](auto &d) { return d.load == load; }))
      return no("a load reads it along two paths");
    auto kept = reachesKeepingRows(load.getResult(), r.axis, [&](OpOperand &use, unsigned at) {
      auto select = dyn_cast<arith::SelectOp>(use.getOwner());
      return select && use.getOperandNumber() == 1 &&
             masksAxisBelow(select.getCondition(), ia->first, at, *w);
    });
    if (!kept)
      return no("a load's rows meet an op that mixes them");
    for (RowReach &k : *kept) {
      auto st = dyn_cast<triton::StoreOp>(k.access);
      if (!st || k.operand != 1 || !masksAxisBelow(st.getMask(), ia->first, k.axis, *w))
        return no("a load's rows reach an access that keeps rows past the bound");
    }
    out.push_back({load, r.axis, r.lift});
  }
  if (dbg)
    llvm::errs() << "[modid] rows: YES, W=" << *w << ", " << out.size() << " load(s) bounded\n";
  return out;
}

// `x < W` ANDed into each load's mask, built where the load is from the dividend through the shape
// ops its address took; masked rows read zero.
static void boundToLiveRows(Operation *remOp, ArrayRef<DeadRowsLoad> loads) {
  for (const DeadRowsLoad &d : loads) {
    triton::LoadOp load = d.load;
    OpBuilder b(load);
    Location loc = load.getLoc();
    auto i1 = [&](Type t) {
      auto rt = cast<RankedTensorType>(t);
      return RankedTensorType::get(rt.getShape(), b.getI1Type(), rt.getEncoding());
    };
    Value live = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt,
                                       remOp->getOperand(0), remOp->getOperand(1));
    for (Operation *op : d.lift) {
      if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op))
        continue;
      OperationState st(loc, op->getName(), ValueRange{live}, TypeRange{i1(op->getResult(0).getType())},
                        op->getAttrs());
      live = b.create(st)->getResult(0);
    }
    auto want = i1(load.getPtr().getType());
    if (live.getType() != want)
      live = triton::gpu::ConvertLayoutOp::create(b, loc, want, live);
    if (Value mask = load.getMask())
      live = arith::AndIOp::create(b, loc, mask, live);
    load.getMaskMutable().assign(live);
    if (!load.getOther()) {
      auto rt = cast<RankedTensorType>(load.getType());
      load.getOtherMutable().assign(arith::ConstantOp::create(
          b, loc, rt, DenseElementsAttr::get(rt, b.getZeroAttr(rt.getElementType()))));
    }
  }
}

LogicalResult PtrAnalysis::visitOperandRem(Operation *op, Value lhs, Value rhs,
                                           Value result, PtrState &state,
                                           const Location loc,
                                           OpBuilder &builder) {
  assert(state.isEmpty());
  if (!isAnalysisingUnstructured)
    return visitOperandRemAsWrap(op, lhs, rhs, result, state, loc, builder);

  assert(enableMakeGatherScatterTensorPtr &&
         "PtrAnalysis: isAnalysisingUnstructured should only be true "
         "when enableMakeGatherScatterTensorPtr is true");
  PtrState wrap;
  if (visitOperandRemAsWrap(op, lhs, rhs, result, wrap, loc, builder)
          .succeeded()) {
    state = std::move(wrap);
    return success();
  }
  return recordDemotion(Demoted::Rem, state.rebuildAsUnsupportedOp(result),
                        result);
}

// EVERY ELEMENT THIS STATE DESCRIBES IS >= 0. Asked term by term: an axis
// walks [offset, offset + (size-1)*stride], so a non-negative offset and a
// non-negative stride keep the whole walk on that side.
static bool stateIsNonNegative(const PtrState &state) {
  if (!nonNegativeOFR(state.baseOffset))
    return false;
  return llvm::all_of(state.axes, [](const PtrState::Axis &ax) {
    return nonNegativeOFR(ax.offset) && nonNegativeOFR(ax.stride);
  });
}

// `rows % m` FOR A ROW CUT whose value is its row index alone: each row holds
// one value, so the remainder is taken once per row on the index. False, and
// the state untouched, for any other state.
static bool remainderOfRows(PtrState &state, Value m, Location loc,
                            OpBuilder &builder) {
  if (llvm::none_of(state.split, [](int32_t n) { return n > 1; }) ||
      (state.baseOffset && !hasConstZero(state.baseOffset)))
    return false;
  int32_t g = state.getNonStructuredDim();
  auto rows = dyn_cast<Value>(state.axes[g].offset);
  auto rowsTy = rows ? dyn_cast<RankedTensorType>(rows.getType()) : nullptr;
  auto n = getConstantIntValue(state.axes[g].size);
  if (!rowsTy || rowsTy.getRank() != 1 || !n || rowsTy.getShape()[0] != *n ||
      getConstantIntValue(state.axes[g].stride) != 1 || !hasConstZero(state.axes[g].shape))
    return false;
  for (auto [d, ax] : llvm::enumerate(state.axes))
    if ((int32_t)d != g &&
        !(hasConstZero(ax.offset) && hasConstZero(ax.stride) &&
          hasConstZero(ax.shape)))
      return false;
  Value k = getValueOrCreateCastToIndexLike(builder, loc,
                                            rowsTy.getElementType(), m);
  Value splat = triton::SplatOp::create(builder, loc, rowsTy, k).getResult();
  state.axes[g].offset =
      arith::RemSIOp::create(builder, loc, rows, splat).getResult();
  return true;
}

// The axis i that carries `(r + i*s) % W` alone: r, the other axes' sum, stays below a divisor of W, i*s and the
// base, so it is `r + (i*s % W)`. -1 where no axis does.
static int axisOfSumWrap(const PtrState &st, int64_t w) {
  for (auto [i, ax] : llvm::enumerate(st.axes)) {
    int64_t unit = std::gcd(w, std::gcd(knownDivisorOFR(ax.stride), knownDivisorOFR(ax.offset)));
    if (st.baseOffset)
      unit = std::gcd(unit, knownDivisorOFR(st.baseOffset));
    int64_t most = 0;
    bool known = !st.hasStep();
    for (auto [j, other] : llvm::enumerate(st.axes)) {
      if (i == j)
        continue;
      auto o = getConstantIntValue(other.offset), s = getConstantIntValue(other.stride),
           n = getConstantIntValue(other.size);
      known &= o && s && n && *o >= 0 && *s >= 0 && hasConstZero(other.shape);
      if (known)
        most += *o + (*n - 1) * *s;
    }
    if (known && most < unit)
      return i;
  }
  return -1;
}

// `x % K` as a wrap. Only of a value >= 0 (remsi truncates, a wrap floors); then
// `(x + n*K) % K == x % K`, so an axis or base K divides both ways drops out as whole laps.
LogicalResult PtrAnalysis::visitOperandRemAsWrap(Operation *op, Value lhs,
                                                 Value rhs, Value result,
                                                 PtrState &state,
                                                 const Location loc,
                                                 OpBuilder &builder) {
  assert(state.isEmpty());

  PtrState rhsState;
  if (visitOperand(rhs, rhsState, loc, builder).failed()) {
    return failure();
  }

  if (!rhsState.scalar) {
    return refuse(op,
                  "only support cases when rhs of remainder contains scalar");
  }

  if (visitOperand(lhs, state, loc, builder).failed()) {
    return failure();
  }

  // When lhs already not structured, just build state from current op.
  if (!state.isStructured()) {
    if (remainderOfRows(state, rhsState.scalar, loc, builder))
      return success();
    dropBaseOffsetTheIndexAlreadyCarries(state);
    return state.rebuildAsGatherScatter(result,
                                        state.getNonStructuredDim());
  }

  // If there are multiple modulo ops on an expression (e.g.: (a % b) % c), we
  // would have already populated the modulo states after visiting the lhs.
  // Assert that all the modulo states are empty.
  // ONE MODULO PER ADDRESS. `(a % b) % c` would put a wrap inside a wrap, and
  // neither slot says that: `shape` is one modulus per axis and `flat_shape`
  // one on their sum, both read as the OUTERMOST thing that happened. At rank 1
  // the index table carries the composition instead; above it there is nowhere
  // to put it.
  if (state.hasModulo()) {
    if (state.getRank() == 1 && enableMakeGatherScatterTensorPtr) {
      dropBaseOffsetTheIndexAlreadyCarries(state);
      return state.rebuildAsGatherScatter(result, 0);
    }
    return refuse(op, "a second modulo on an address that already wraps, and "
                      "no axis is free to carry it");
  }



  auto foldBaseIntoWrap = [&](uint64_t wrapped) {
    if (!state.baseOffset)
      return;
    state.axes[wrapped].offset =
        addOFRs(state.axes[wrapped].offset, state.baseOffset, loc, builder);
    state.baseOffset = OpFoldResult();
  };

  // THE WRAPPED AXIS IS THE ONE THAT REACHES THE SUM the `%` is taken of, at
  // any rank. An axis reaches it only by CONTRIBUTING: a size-1 axis holds one
  // element and a stride-0 axis does not move, so neither adds anything the
  // modulo can act on. The wrap goes on the single axis that does contribute,
  // and two of those do not say which. Read from the STATE, which has a size
  // and a stride per axis at every rank -- the op's result type is not a tensor
  // when the `%` is on a scalar.
  if (state.getRank() == 0) {
    return refuse(op, "a modulo on a scalar wraps no axis");
  }

  if (auto k = getConstantIntValue(OpFoldResult(rhsState.scalar));
      k && *k > 1 && stateIsNonNegative(state)) {
    for (auto &ax : state.axes) {
      if (dividesOFR(ax.offset, *k) && dividesOFR(ax.stride, *k)) {
        ax.offset = builder.getIndexAttr(0);
        ax.stride = builder.getIndexAttr(0);
      }
    }
    if (state.baseOffset && dividesOFR(state.baseOffset, *k))
      state.baseOffset = OpFoldResult();
  }

  auto opShape = state.getStaticSizes();
  int wrapped = -1;
  bool twoWide = false;
  for (int i = 0; i < (int)opShape.size(); i++) {
    auto stride = getIntAttr(state.axes[i].stride);
    if (opShape[i] <= 1 || (stride && *stride == 0))
      continue;
    if (wrapped >= 0) {
      twoWide = true;
      break;
    }
    wrapped = i;
  }
  // NO AXIS REACHES IT AT ALL means every element holds the same value, so the
  // `%` is on a CONSTANT. Fold it into that value and leave no wrap behind: a
  // shape on an axis that does not move is a modulo no descriptor can walk, and
  // it leaves `scalar` holding the PRE-wrap number -- which is why mulState has
  // to refuse a wrapped operand rather than scale by it.
  if (wrapped < 0) {
    OpFoldResult total = state.baseOffset;
    for (auto &ax : state.axes)
      total = total ? addOFRs(total, ax.offset, loc, builder) : ax.offset;
    total = remOFRs(total, rhsState.scalar, loc, builder);
    for (auto &ax : state.axes)
      ax.offset = builder.getIndexAttr(0);
    state.baseOffset = total;
    if (state.scalar)
      state.scalar = ofrToIndexValue(total, loc, builder);
    return success();
  }

  if (!stateIsNonNegative(state))
    return refuse(op, "a modulo of a value that may be negative: remsi "
                      "truncates toward zero, a wrap is the floor's");
  // TWO WIDE AXES MEANS THE `%` IS ON THE SUM, not on either of them. It has a
  // slot of its own: every axis then goes inside it, which is why the base
  // folds onto an axis here exactly as it does for a per-axis wrap.
  if (auto w = getConstantIntValue(OpFoldResult(rhsState.scalar)); twoWide && w && *w > 0)
    if (int alone = axisOfSumWrap(state, *w); alone >= 0) {
      wrapped = alone;
      twoWide = false;
    }
  foldBaseIntoWrap(wrapped);
  if (twoWide) {
    state.flatShape = rhsState.scalar;
    return success();
  }

  // AND A WRAP THAT CANNOT FIRE IS NOT A WRAP. This is the sibling of the
  // `wrapped < 0` arm above: there no axis reaches the `%`, here one does and
  // never crosses it. The lhs's range is final at this line -- every later term
  // is added OUTSIDE the modulo -- so consuming it now is what the slot means.
  if (triton::wrapNeverFires(OpFoldResult(rhsState.scalar),
                             state.axes[wrapped].offset,
                             state.axes[wrapped].stride, opShape[wrapped]))
    return success();

  // NOR DOES ONE THAT TURNS ONLY BETWEEN TILES: the axis takes n steps of s
  // with s*n | K from a multiple of s*n, so the tile lies inside one run of K
  // and only where it starts is wrapped.
  if (auto k = getConstantIntValue(OpFoldResult(rhsState.scalar)),
      s = getConstantIntValue(state.axes[wrapped].stride);
      k && s && *s > 0 && *k % (*s * opShape[wrapped]) == 0 &&
      dividesOFR(state.axes[wrapped].offset, *s * opShape[wrapped])) {
    state.axes[wrapped].offset = remOFRs(state.axes[wrapped].offset,
                                         rhsState.scalar, loc, builder);
    return success();
  }

  state.axes[wrapped].shape = rhsState.scalar;
  return success();
}

// `x & (2^k - 1)` KEEPS THE LOW k BITS, which is `x % 2^k` while x cannot go
// negative. Writes the two operands of that remainder and answers whether the
// `and` is one; `k >= 1` because a modulo of 1 is the constant 0.
static bool bitMaskAsModulo(arith::AndIOp andOp, Value &dividend,
                            Value &modulus, const Location loc,
                            OpBuilder &builder) {
  // ASKED OF THE TYPE: `and` is one op at every width and means logical and at
  // i1, where the low bit is the value itself and no address is involved.
  auto ty = andOp.getType();
  auto elemTy = isa<ShapedType>(ty) ? cast<ShapedType>(ty).getElementType() : ty;
  if (!isa<IntegerType>(elemTy) || elemTy.getIntOrFloatBitWidth() <= 1)
    return false;
  // EITHER SIDE MAY CARRY THE MASK -- `and` is commutative and nothing on the
  // way here puts constants on the right.
  for (unsigned i : {1u, 0u}) {
    auto m = triton::constantIntOrSplat(andOp->getOperand(i));
    if (!m || *m <= 0 || ((*m + 1) & *m) != 0)
      continue;
    Value x = andOp->getOperand(1 - i);
    if (!isNonNegative(x))
      continue;
    dividend = x;
    modulus = arith::ConstantIndexOp::create(builder, loc, *m + 1);
    return true;
  }
  return false;
}

// AN UNSIGNED `//` OR `%` OF A NON-NEGATIVE VALUE IS THE SIGNED ONE. The two
// agree on every value whose sign bit is clear, and a bit pattern this analysis
// would read as negative is not an address either way. Routed to the signed
// arms so a `//` has one reading and a `%` has one, rather than two that drift.
LogicalResult PtrAnalysis::visitOperandUnsigned(Operation *op, PtrState &state,
                                                const Location loc,
                                                OpBuilder &builder) {
  assert(state.isEmpty());
  bool isRem = isa<arith::RemUIOp>(op);
  Value lhs = op->getOperand(0), rhs = op->getOperand(1);
  Value result = op->getResult(0);
  if (isNonNegative(lhs) && isNonNegative(rhs))
    return isRem ? visitOperandRem(op, lhs, rhs, result, state, loc, builder)
                 : visitOperandDiv(op, lhs, rhs, result, state, loc, builder);
  if (!enableMakeGatherScatterTensorPtr)
    return failure();
  return recordDemotion(isRem ? Demoted::Rem : Demoted::Div,
                        state.rebuildAsUnsupportedOp(result), result);
}

// A BIT MASK IS A WRAP, and reading it as one is all this arm adds: what it
// cannot read leaves by the same exit an `and` took before the arm existed.
LogicalResult PtrAnalysis::visitOperandAnd(arith::AndIOp andOp, PtrState &state,
                                           const Location loc,
                                           OpBuilder &builder) {
  assert(state.isEmpty());
  Value dividend, modulus;
  if (bitMaskAsModulo(andOp, dividend, modulus, loc, builder)) {
    if (!isAnalysisingUnstructured)
      return visitOperandRemAsWrap(andOp, dividend, modulus,
                                   andOp.getResult(), state, loc, builder);
    PtrState wrap;
    if (visitOperandRemAsWrap(andOp, dividend, modulus, andOp.getResult(),
                              wrap, loc, builder)
            .succeeded()) {
      state = std::move(wrap);
      return success();
    }
  }
  if (!enableMakeGatherScatterTensorPtr)
    return failure();
  return recordDemotion(Demoted::Chosen,
                        state.rebuildAsUnsupportedOp(andOp.getResult()),
                        andOp.getResult());
}

// The state describes the EXTENDED value, so a per-element tensor offset it
// carries must be widened here. Fixed where the width is lost, not where a
// later consumer trips on it.
LogicalResult PtrAnalysis::visitOperandExtSI(arith::ExtSIOp extOp,
                                             PtrState &state,
                                             const Location loc,
                                             OpBuilder &builder) {
  assert(state.isEmpty());
  if (visitOperand(extOp.getIn(), state, loc, builder).failed())
    return failure();

  // THE STATE STANDS FOR THE WIDE VALUE, so it has to carry the wide tensor:
  // visiting the input alone leaves it holding the narrow one.
  if (auto resTy = dyn_cast<RankedTensorType>(extOp.getType()))
    state.widenOffsets(resTy.getElementType(), builder, loc);
  return success();
}

// DOES EVERY ELEMENT OF THIS STATE HOLD THE SAME VALUE? A splat does, and so
// does a scalar: no axis moves and none is folded or stepped.
static bool stateStandsStill(const PtrState &st) {
  return llvm::all_of(st.axes, [](const PtrState::Axis &ax) {
    return hasConstZero(ax.stride) && hasConstZero(ax.offset) &&
           hasConstZero(ax.shape) && ax.step == 0;
  });
}

// THE RANGE EVERY ELEMENT OF A TENSOR STATE FALLS IN. An axis walks
// [offset, offset + (size-1)*stride]; a wrap or a step makes the walk something
// else and a scalar is not this question, so all three answer "unknown".
static std::optional<std::pair<int64_t, int64_t>>
tensorValueRange(const PtrState &st) {
  if (st.scalar || st.getRank() == 0 || !st.isStructured())
    return std::nullopt;
  int64_t lo = 0, hi = 0;
  if (st.baseOffset) {
    auto b = getConstantIntValue(st.baseOffset);
    if (!b)
      return std::nullopt;
    lo = hi = *b;
  }
  for (auto &ax : st.axes) {
    if (!hasConstZero(ax.shape) || ax.step != 0)
      return std::nullopt;
    auto o = getConstantIntValue(ax.offset);
    auto sd = getConstantIntValue(ax.stride);
    auto n = getConstantIntValue(ax.size);
    if (!o || !sd || !n || *n < 1)
      return std::nullopt;
    int64_t last = *o + (*n - 1) * *sd;
    lo += std::min(*o, last);
    hi += std::max(*o, last);
  }
  return std::make_pair(lo, hi);
}

// A CLAMP IS NOT AFFINE. `max(t, 4)` is 4 on the first four lanes and t after,
// and no offset/stride pair says that -- so a `make_tptr` cannot carry one and
// picking an operand to keep is a WRONG ADDRESS, not a conservative one. There
// are three honest answers and this gives all three.
LogicalResult PtrAnalysis::visitOperandClamp(Operation *op, bool isMin,
                                             PtrState &state,
                                             const Location loc,
                                             OpBuilder &builder) {
  assert(state.isEmpty());
  Value lhs = op->getOperand(0), rhs = op->getOperand(1);
  Value result = op->getResult(0);

  PtrState lhsState, rhsState;
  if (visitOperand(lhs, lhsState, loc, builder).failed() ||
      visitOperand(rhs, rhsState, loc, builder).failed())
    return failure();

  // ONE: TWO NUMBERS CLAMP TO A NUMBER. Neither side varies, so the result does
  // not either -- mint the comparison and let the address ride on it.
  if (lhsState.scalar && rhsState.scalar && stateStandsStill(lhsState) &&
      stateStandsStill(rhsState)) {
    Value a = ofrToIndexValue(lhsState.scalar, loc, builder);
    Value b = ofrToIndexValue(rhsState.scalar, loc, builder);
    Value clamped = isMin ? arith::MinSIOp::create(builder, loc, a, b).getResult()
                          : arith::MaxSIOp::create(builder, loc, a, b).getResult();
    state = lhsState.getRank() >= rhsState.getRank() ? lhsState : rhsState;
    state.scalar = clamped;
    state.baseOffset = clamped;
    return success();
  }

  // TWO: A CLAMP THAT NEVER FIRES IS THE IDENTITY. `max(idx, 0)` where idx
  // cannot go below 0, `min(idx, N-1)` where its walk ends before N -- the
  // shape every bounds-safe kernel writes, and the only one that stays affine.
  //
  // AND THE TWO SIDES NEED DIFFERENT PROOFS ABOUT THE BOUND. `min(v, c)` is v
  // where v never reaches c, so a LOWER bound on c settles it and a runtime
  // `pid + 4096` has one. `max(v, c)` is v where v never falls to c, which
  // needs an UPPER bound, and a program id has none.
  auto clampIsIdentity = [&](const PtrState &walk, const PtrState &bnd) {
    if (!bnd.scalar || !stateStandsStill(bnd))
      return false;
    auto range = tensorValueRange(walk);
    if (!range)
      return false;
    if (isMin) {
      auto lo = lowerBoundOf(bnd.scalar);
      return lo.has_value() && range->second <= *lo;
    }
    auto hi = getConstantIntValue(bnd.scalar);
    return hi.has_value() && range->first >= *hi;
  };
  if (clampIsIdentity(lhsState, rhsState)) {
    state = lhsState;
    return success();
  }
  if (clampIsIdentity(rhsState, lhsState)) {
    state = rhsState;
    return success();
  }

  // THREE: AND OTHERWISE IT IS ONE ADDRESS PER ELEMENT. The clamp is real, so
  // the index table carries it -- which is also what makes the offsets of a
  // gather that clamps into range actually be in range.
  if (!enableMakeGatherScatterTensorPtr)
    return failure();
  return recordDemotion(Demoted::Chosen, state.rebuildAsUnsupportedOp(result),
                        result);
}


LogicalResult PtrAnalysis::visitOperandMakeRange(triton::MakeRangeOp rangeOp,
                                                 PtrState &state, Location loc,
                                                 OpBuilder &builder) {
  assert(state.isEmpty());

  auto tensorShape = cast<ShapedType>(rangeOp.getType()).getShape();

  auto start = rangeOp.getStart();
  auto end = rangeOp.getEnd();
  auto stride = (end - start + tensorShape[0] - 1) / tensorShape[0];
  assert(stride == 1 &&
         "Expect make_range op to always return tensor of stride 1");

  state.axes.push_back({builder.getIndexAttr(start),
                        builder.getIndexAttr(tensorShape[0]),
                        builder.getIndexAttr(stride), builder.getIndexAttr(0)});
  return success();
}

// expand_dims moves what the axes carry, so a base offset settles onto axis 0
// first and is shifted with it.
LogicalResult
PtrAnalysis::visitOperandExpandDims(triton::ExpandDimsOp expandDimsOp,
                                    PtrState &state, const Location loc,
                                    OpBuilder &builder) {
  assert(state.isEmpty());

  if (visitOperand(expandDimsOp.getSrc(), state, loc, builder).failed()) {
    return failure();
  }

  auto dstShape =
      cast<ShapedType>(expandDimsOp.getResult().getType()).getShape();
  auto axis = expandDimsOp.getAxis();

  assert(dstShape[axis] == 1 &&
         "expect changed dimension to be 1 in expand_dims");

  // A TENSOR OFFSET STANDS AT THE STATE'S RANK, SO IT MOVES WITH IT. An
  // unstructured dim's offset is one value per element of the tile, and
  // rebuildAsUnsupportedOp records it at whatever rank the value HAD when the
  // state fell unstructured. Leaving it behind gives one dim two spellings, and
  // addState then has to add `tensor<64xi32>` to `tensor<64x1xi32>` -- which is
  // resnet18's first conv. `tensor.expand_shape` and not `tt.expand_dims`
  // because the gather slot collapses the row back and MLIR folds that pair.
  for (auto &ax : state.axes)
    if (auto v = dyn_cast<Value>(ax.offset))
      if (auto ty = dyn_cast<RankedTensorType>(v.getType())) {
        if (ty.getRank() == 0)
          continue;
        SmallVector<int64_t> newShape(ty.getShape());
        newShape.insert(newShape.begin() + axis, 1);
        // Source dim `src` becomes result dim `src + (src >= axis)`, and the
        // unit axis joins the group next to it.
        SmallVector<ReassociationIndices> reassoc;
        for (int64_t src = 0; src < ty.getRank(); src++)
          reassoc.push_back({src + (src >= (int64_t)axis ? 1 : 0)});
        if (axis == 0)
          reassoc.front().insert(reassoc.front().begin(), 0);
        else
          reassoc[std::min<int64_t>((int64_t)axis - 1, ty.getRank() - 1)]
              .push_back(axis);
        Attribute enc;
        if (auto ranked = dyn_cast<RankedTensorType>(ty))
          enc = triton::reshapeEncoding(ranked.getShape(), ranked.getEncoding(), newShape);
        ax.offset = tensor::ExpandShapeOp::create(
                  builder, loc,
                  RankedTensorType::get(newShape, ty.getElementType(), enc), v,
                  reassoc)
                  .getResult();
      }

  // insert dimension info -- AT THE TENSOR AXIS'S STATE POSITION, which is the
  // axis number itself until some earlier axis has been split.
  auto at = state.axisRange(axis).first;
  expandTensorAxis(state, axis, at,
                   {builder.getIndexAttr(0), builder.getIndexAttr(1),
                    builder.getIndexAttr(0), builder.getIndexAttr(0)});

  return success();
}

LogicalResult
PtrAnalysis::visitOperandBroadcast(triton::BroadcastOp broadcastOp,
                                   PtrState &state, const Location loc,
                                   OpBuilder &builder) {
  assert(state.isEmpty());

  auto src = broadcastOp.getSrc();
  auto dst = broadcastOp.getResult();

  if (!isa<ShapedType>(src.getType())) {
    return refuse(broadcastOp, "Unsupported broadcast source type");
  }

  auto srcShape = cast<ShapedType>(src.getType()).getShape();
  auto dstShape = cast<ShapedType>(dst.getType()).getShape();

  assert(srcShape.size() == dstShape.size() &&
         "rank of source and destination should match");

  if (visitOperand(src, state, loc, builder).failed()) {
    return failure();
  }

  // A WIDENED AXIS HOLDS ONE VALUE REPEATED, so its stride is 0 and this says
  // so instead of inheriting whatever the size-1 axis carried. Today the two
  // agree -- the only size-1 axis with a non-zero stride is `make_range(0, 1)`,
  // which the pass folds to a splat before this is reached -- so writing the 0
  // changes no output and stops resting on that fold.
  //
  // AND THE AXIS IS THE TENSOR'S, NOT THE STATE'S. A split axis holds several
  // state axes, so `i` addresses a RANGE; a widened one is stride 0 throughout,
  // which makes its split meaningless, so the group collapses back to one axis.
  for (size_t i = 0; i < dstShape.size(); i++) {
    if (srcShape[i] == dstShape[i]) {
      continue;
    } else if (srcShape[i] < dstShape[i]) {
      auto [b, e] = state.axisRange(i);
      state.axes[b].size = builder.getIndexAttr(dstShape[i]);
      state.axes[b].stride = builder.getIndexAttr(0);
      state.axes[b].step = 0;   // stride 0 -- `(p//K)*0` is 0 whatever K is
      if (e > b + 1)
        collapseTensorAxisGroup(state, i, b, e);
    } else {
      llvm_unreachable("unexpected dimensions used in broadcast");
    }
  }
  return success();
}

// A splatted scalar belongs to no axis, so it goes to baseOffset rather than
// being parked on the outermost dim.
LogicalResult PtrAnalysis::visitOperandSplat(triton::SplatOp splatOp,
                                             PtrState &state,
                                             const Location loc,
                                             OpBuilder &builder) {
  assert(state.isEmpty());

  auto src = splatOp.getSrc();
  auto dst = splatOp.getResult();
  auto dstShape = cast<ShapedType>(dst.getType()).getShape();

  if (visitOperand(src, state, loc, builder).failed()) {
    return failure();
  }

  if (isa<IntegerType, IndexType, triton::PointerType>(src.getType())) {
    for (auto s : dstShape) {
      state.axes.push_back({builder.getIndexAttr(0), builder.getIndexAttr(s),
                            builder.getIndexAttr(0), builder.getIndexAttr(0)});
    }
  } else {
    return refuse(splatOp, "unsupported splat pattern");
  }

  if (state.scalar)
    state.baseOffset = state.scalar;

  return success();
}

// `p // K` WHERE K DOES NOT DIVIDE THE STRIDE. The axis is really two --
// p = outer*K + inner, and the value is `outer` -- so the state either GROWS an
// axis (a split, exact when K divides the extent) or records the PERIOD and
// lets the consumer walk the runs (a step, for when it does not). Everything
// here writes into `state`, and every exit that is not success leaves the
// division to `giveUp`, which demotes rather than fails.
LogicalResult PtrAnalysis::divideByReshapingTheAxis(
    PtrState &state, const PtrState &lhsState, int axis, int64_t k, int64_t s,
    int64_t n, Operation *divOp, OpBuilder &builder,
    llvm::function_ref<LogicalResult(const char *)> giveUp) {
  // `axis` is a STATE axis, and it is a tensor axis only while nothing has
  // split yet -- so a second split of one state is v1's refusal, not a
  // guess about which axis the number names.
  //
  // `x // K` DOES NOT RESTRUCTURE THIS ADDRESS: either the flag is off, or
  // this is the retry that follows a merge the restructuring made impossible.
  // THE TWO ARE ONE ANALYSIS. Leaving the split on for the retry left a split
  // axis facing the index table the un-minted step had become, and a merge has
  // no way to join those -- the address then fell TWO rungs, which is the very
  // thing the retry exists to prevent.
  if (!splitSteppedAxes || unmintDivision)
    return giveUp(unmintDivision
                      ? "x // K is un-minted here, because a merge could not "
                        "take what it built"
                      : "splitting is off");
  // AND THE ACCESS'S MASK HAS TO SURVIVE THE CUT. `axis` is a tensor axis
  // here -- nothing has split yet, the check below says so -- so it indexes
  // the box directly.
  if (splitCrossesLoop)
    return giveUp("this pointer crosses a loop boundary, where "
                  "get_structured_state counts its results by the tensor");
  if (axis < (int)unsplittableAxes.size() && unsplittableAxes[axis])
    return giveUp("the access's mask has a bound this axis cannot keep "
                  "across a cut");
  if (s != 1)
    return giveUp("the axis stride is not 1, so the index is not the divided value");
  if (!lhsState.split.empty())
    return giveUp("this state has already split an axis");
  if (!stateIsNonNegative(lhsState))
    return giveUp("the dividend may be negative, and divsi truncates toward zero "
                  "where the runs a split writes are the floor's");
  state = lhsState;
  for (auto &ax : state.axes)
    ax.offset = builder.getIndexAttr(*getConstantIntValue(ax.offset) / k);
  if (state.baseOffset)
    state.baseOffset =
        divideExactly(state.baseOffset, k, divOp->getLoc(), builder);
  // outer counts the runs and is the quotient itself; inner stands still.
  // A wrap rides the OUTER half at W/k -- splitAxisBy refuses a wrapped
  // axis on purpose (alignSplits must not move one), so it is lifted off
  // here and put back where it belongs.
  auto w = getConstantIntValue(state.axes[axis].shape);
  state.axes[axis].shape = builder.getIndexAttr(0);
  if (splitAxisBy(state, axis, k, /*outer=*/1, /*inner=*/0, builder)
          .succeeded()) {
    if (w && *w)
      state.axes[state.axisRange(axis).first].shape =
          builder.getIndexAttr(*w / k);
    return success();
  }
  state.axes[axis].shape = w ? builder.getIndexAttr(*w) : state.axes[axis].shape;

  // BOTH OF THESE ARE PROPERTIES OF A STEPPED AXIS, so they gate the
  // composition below as much as a fresh step.
  if (w && *w)
    return giveUp("a stepped axis cannot also wrap");
  if (state.flatShape)
    return giveUp("a stepped axis cannot sit under a sum wrap");
  // (p // K1) // K2 == p // (K1*K2) -- compose rather than refuse, and
  // BEFORE the extent test: splitAxisBy refuses a stepped axis by rule, so
  // an extent that divides says nothing about THIS division.
  if (state.stepOf(axis)) {
    state.axes[axis].step *= k;
    return success();
  }
  // K DOES NOT DIVIDE THE EXTENT, so the runs are not all K long and no
  // uniform pair of axes says it. The step slot says the PERIOD instead
  // and a02 derives the runs, the way it already does from a wrap.
  if (n % k == 0)
    return giveUp("the extent divides but the split still refused");
  // A FRESH STEP. The period is all the slot carries; the consumer walks the
  // runs off it, 11, 11, 10 for 32 // 11.
  state.axes[axis].step = k;
  return success();
}

// `(off + p*s) // k` WHERE k DOES NOT DIVIDE off. Nobody here knows where the
// runs of k start, but with g*s | k and g*s | off the g consecutive values from
// a multiple of g*s never cross a multiple of k. So the axis is cut into
// [n/g, g] -- the inner half constant, the outer half one gather index per row
// -- and g is the largest such number the IR proves, which makes the cut a
// property of the program, not of a shape. Rank 1 only: the row index is the
// 1-D form a gather takes, and a wider state has no single axis for it.
LogicalResult PtrAnalysis::divideIntoRows(PtrState &state,
                                          const PtrState &lhsState, int64_t k,
                                          Value result, OpBuilder &builder) {
  if (unmintDivision || !enableMakeGatherScatterTensorPtr ||
      !splitSteppedAxes || splitCrossesLoop)
    return failure();
  auto resTy = dyn_cast<RankedTensorType>(result.getType());
  if (!resTy || resTy.getRank() != 1 || lhsState.getRank() != 1 ||
      !lhsState.split.empty() || lhsState.hasStep() ||
      !hasConstZero(lhsState.axes[0].shape) || !lhsState.isStructured())
    return failure();
  const auto &ax = lhsState.axes[0];
  auto s = getConstantIntValue(ax.stride);
  auto n = getConstantIntValue(ax.size);
  // `divsi` truncates toward zero, so the runs are the floor's only where
  // nothing goes negative.
  if (!s || !n || *s <= 0 || !nonNegativeOFR(lhsState.baseOffset) ||
      !nonNegativeOFR(ax.offset))
    return failure();
  int64_t d = std::gcd(k, std::gcd(knownDivisorOFR(lhsState.baseOffset),
                                   knownDivisorOFR(ax.offset)));
  if (d % *s != 0)
    return failure();
  int64_t g = std::gcd(*n, d / *s);
  // The access's box has to be cut at the same rows.
  if (!maskGrain.empty())
    g = std::gcd(g, maskGrain[0]);
  if (g <= 1 || *n / g < 2)
    return failure();
  auto loc = result.getLoc();
  Attribute tileEnc =
      triton::reshapeEncoding(resTy.getShape(), resTy.getEncoding(),
                              {*n / g, g});
  if (resTy.getEncoding() && !tileEnc)
    return failure();
  // ONE INDEX PER ROW MEANS ONE ROW ACROSS EVERY LANE. A layout that spreads
  // the rows themselves over lanes (g shorter than the lanes) would need a
  // different index on each lane, which is the per-element gather again.
  if (tileEnc) {
    auto ll = triton::gpu::toLinearLayout({*n / g, g}, tileEnc);
    for (auto &[inDim, bases] : ll.getBases())
      if (inDim.str() != "register")
        for (auto &b : bases)
          if (b[0] != 0)
            return failure();
  }
  auto rowsTy = RankedTensorType::get(
      {*n / g}, resTy.getElementType(),
      tileEnc ? triton::axisEncoding(tileEnc, 2, 0) : Attribute());
  OpFoldResult off = addBaseOffsets(lhsState.baseOffset, ax.offset, loc, builder);
  Value starts = rowStarts(builder, loc, off, g * *s, k, /*isRem=*/false, rowsTy);
  state = PtrState();
  state.axes = {{starts, builder.getIndexAttr(*n / g), builder.getIndexAttr(1),
                 builder.getIndexAttr(0)},
                {builder.getIndexAttr(0), builder.getIndexAttr(g),
                 builder.getIndexAttr(0), builder.getIndexAttr(0)}};
  state.split = {2};
  return success();
}

// `(x + i*s) / k == x/k + i*(s/k)` FOR AN AXIS k DIVIDES when the whole dividend
// is >= 0 (divsi then floors). Scales stride and wrap in place (the caller divides
// offsets); returns the other varying axis, -2 if two remain, -3 if maybe negative.
static int scaleWholeBlockAxes(PtrState &state, int64_t k, OpBuilder &builder) {
  if (!stateIsNonNegative(state))
    return -3;
  SmallVector<int> whole, rest;
  for (auto [d, ax] : llvm::enumerate(state.axes)) {
    if (hasConstZero(ax.stride))
      continue;
    auto s = getConstantIntValue(ax.stride);
    bool blocks = s && *s % k == 0 && !state.stepOf(d);
    (blocks ? whole : rest).push_back(d);
  }
  if (rest.size() > 1)
    return -2;
  if (rest.empty())
    rest.push_back(whole.pop_back_val());
  for (int d : whole) {
    auto &ax = state.axes[d];
    ax.stride = builder.getIndexAttr(*getConstantIntValue(ax.stride) / k);
    if (auto w = getConstantIntValue(ax.shape); w && *w)
      ax.shape = builder.getIndexAttr(*w / k);
  }
  return rest.front();
}

// `(a + b) / K` is `a/K + b/K` only when every term divides exactly: one axis may
// vary besides those stepping in whole blocks of K, every constant a multiple of K.
LogicalResult PtrAnalysis::visitOperandDiv(Operation *divOp, Value lhs,
                                           Value rhs, Value result,
                                           PtrState &state, const Location loc,
                                           OpBuilder &builder) {
  PtrState lhsState;
  if (visitOperand(lhs, lhsState, loc, builder).failed())
    return failure();

  PtrState rhsState;
  if (visitOperand(rhs, rhsState, loc, builder).failed())
    return failure();

  // AND A REFUSAL HERE IS A DEMOTION, NOT A FAILURE. Before this arm existed a
  // division took the no-arm exit, which records the value as an unstructured
  // offset; returning failure() instead would refuse the whole access.
  // THE REASON IS THE ONLY ACTIONABLE PART. "106 divisions demoted" says how
  // big the class is; "36 of them because the stride is not 1" says what to
  // build next, and each name below is one such thing.
  auto giveUp = [&](const char *why) -> LogicalResult {
    demotionCounts.divReasons[why]++;
    lastRefusal = why;
    if (!enableMakeGatherScatterTensorPtr)
      return failure();
    state = PtrState();
    return recordDemotion(Demoted::Div,
                          state.rebuildAsUnsupportedOp(result), result);
  };

  auto k = rhsState.scalar
               ? getConstantIntValue(OpFoldResult(rhsState.scalar))
               : std::nullopt;
  if (!k || *k <= 1 || lhsState.scalar || lhsState.source ||
      lhsState.flatShape)
    return giveUp("the divisor is not a constant > 1, or the value is a scalar, a base or sum-wrapped");
  // WHICH axis carries it is the actionable half: the split reshapes exactly
  // one axis, and every other axis in this arm has stride 0.
  for (auto [d, ax] : llvm::enumerate(lhsState.axes))
    if (!hasConstZero(ax.shape)) {
      if (hasConstZero(lhsState.axes[d].stride))
        return giveUp("a STILL axis carries a wrap");
      // A WRAP THE DIVISOR DIVIDES SURVIVES THE DIVISION, at W/k:
      //     (x mod W) / k  ==  (x / k) mod (W / k)      when k | W
      // Both arms below carry it, so only an indivisible one refuses here.
      auto w = getConstantIntValue(ax.shape);
      if (!w || *w % *k != 0)
        return giveUp("the WALKING axis carries a wrap the divisor does not "
                      "divide");
    }

  auto exact = [&](OpFoldResult ofr) {
    auto c = getConstantIntValue(ofr);
    return c && *c % *k == 0;
  };
  // WHETHER IT IS UNKNOWN OR MERELY UNALIGNED IS THE ACTIONABLE HALF: an
  // unaligned constant shifts the first run, a runtime one means nobody here
  // knows where the runs fall at all.
  bool offsetsExact = !lhsState.baseOffset ||
                      dividesOFR(lhsState.baseOffset, *k);
  for (auto &ax : lhsState.axes)
    offsetsExact &= exact(ax.offset);
  // A TILE INSIDE ONE RUN OF K: besides the axes that step in whole blocks of
  // K, one of n at stride s with s*n | K, the base a multiple of s*n and every
  // axis offset 0, so `(base + i*s) / K` is base / K for every i -- the
  // quotient stands still along that axis.
  if (lhsState.baseOffset && lhsState.split.empty() &&
      llvm::all_of(lhsState.axes,
                   [](const auto &ax) { return hasConstZero(ax.offset); }) &&
      llvm::any_of(lhsState.axes,
                   [](const auto &ax) { return !hasConstZero(ax.stride); })) {
    PtrState scaled = lhsState;
    int walking = scaleWholeBlockAxes(scaled, *k, builder);
    auto s = walking >= 0 ? getConstantIntValue(scaled.axes[walking].stride) : std::nullopt;
    auto n = walking >= 0 ? getConstantIntValue(scaled.axes[walking].size) : std::nullopt;
    if (s && n && *s > 0 && *n > 1 && *k % (*s * *n) == 0 &&
        hasConstZero(scaled.axes[walking].shape) && !scaled.stepOf(walking) &&
        dividesOFR(scaled.baseOffset, *s * *n)) {
      state = scaled;
      state.axes[walking].stride = builder.getIndexAttr(0);
      state.baseOffset = divideExactly(state.baseOffset, *k, divOp->getLoc(), builder);
      return success();
    }
  }
  if (!offsetsExact &&
      divideIntoRows(state, lhsState, *k, result, builder).succeeded()) {
    demotionCounts.divIntoRows++;
    return success();
  }
  if (lhsState.baseOffset && !dividesOFR(lhsState.baseOffset, *k))
    return giveUp(getConstantIntValue(lhsState.baseOffset)
                      ? "the base offset is a constant the divisor does not "
                        "divide"
                      : "the base offset is not known here");
  for (auto [o, _sz, _st, _sh, _k] : lhsState.axes)
    if (!exact(o))
      return giveUp("an axis offset is not a multiple of the divisor");

  int axis = -1;
  for (uint64_t i = 0; i < lhsState.axes.size(); i++) {
    if (hasConstZero(lhsState.axes[i].stride))
      continue;
    if (axis >= 0) {
      axis = scaleWholeBlockAxes(lhsState, *k, builder);
      if (axis == -3)
        return giveUp("more than one axis varies, and the dividend may be "
                      "negative");
      if (axis == -2)
        return giveUp("more than one axis varies");
      break;
    }
    axis = i;
  }

  // DECIDED BEFORE ANYTHING IS WRITTEN, so a refusal leaves the state clean for
  // the demotion above.
  std::optional<int64_t> s, n;
  if (axis >= 0) {
    s = getConstantIntValue(lhsState.axes[axis].stride);
    n = getConstantIntValue(lhsState.axes[axis].size);
    if (!s || !n)
      return giveUp("the axis extent or stride is not a constant");
    // THE OTHER CASE IS AN AXIS SPLIT. `p // K` is constant on runs of K, so
    // the axis is really two: p = outer*K + inner, and the value is `outer`.
    // The state then carries more axes than the tensor does, which is what
    // `split` records and what alignSplits reconciles at every add.
    if (*s % *k != 0)
      return divideByReshapingTheAxis(state, lhsState, axis, *k, *s, *n, divOp,
                                      builder, giveUp);
  }

  state = lhsState;
  auto scale = [&](OpFoldResult ofr) {
    return builder.getIndexAttr(*getConstantIntValue(ofr) / *k);
  };
  for (auto &ax : state.axes)
    ax.offset = scale(ax.offset);
  if (state.baseOffset)
    state.baseOffset =
        divideExactly(state.baseOffset, *k, divOp->getLoc(), builder);

  if (axis >= 0) {
    // THE AXIS ALREADY STEPS IN WHOLE BLOCKS, so the division is exact on it
    // too and no split is needed -- the shape a reshape would have written,
    // arriving as arithmetic instead.
    state.axes[axis].stride = builder.getIndexAttr(*s / *k);
    if (auto w = getConstantIntValue(state.axes[axis].shape))
      if (*w)
        state.axes[axis].shape = builder.getIndexAttr(*w / *k);
  }
  return success();
}

LogicalResult PtrAnalysis::visitOperandSub(arith::SubIOp subOp,
                                           PtrState &state, const Location loc,
                                           OpBuilder &builder) {
  PtrState lhsState;
  if (visitOperand(subOp.getLhs(), lhsState, loc, builder).failed()) {
    return failure();
  }

  PtrState rhsState;
  if (visitOperand(subOp.getRhs(), rhsState, loc, builder).failed()) {
    return failure();
  }

  // ONLY A SCALAR MAY BE SUBTRACTED, and a splat constant is the only shape
  // that reaches here: 32 of 32 subtractions in an address over tests/cases
  // have a constant rhs. NOT BECAUSE A NEGATIVE STRIDE IS UNSPELLABLE -- it
  // lowers (negative_stride_lowers.mlir) -- but because negating a state that
  // varies means negating every axis's stride and offset, and deciding what a
  // negated wrap is. Nothing asks.
  if (!rhsState.scalar || rhsState.source) {
    LLVM_DEBUG(subOp->emitRemark(
        "PtrAnalysis: only support subtracting a scalar from a pointer state"));
    // A REFUSAL IS A DEMOTION, the no-arm exit this used to take.
    if (!enableMakeGatherScatterTensorPtr)
      return failure();
    state = PtrState();
    return recordDemotion(Demoted::Sub,
                          state.rebuildAsUnsupportedOp(subOp.getResult()),
                          subOp.getResult());
  }

  OpFoldResult zero = builder.getIndexAttr(0);
  rhsState.scalar = getValueOrCreateConstantIndexOp(
      builder, loc, subOFRs(zero, OpFoldResult(rhsState.scalar), loc, builder));
  if (rhsState.baseOffset)
    rhsState.baseOffset = subOFRs(zero, rhsState.baseOffset, loc, builder);

  return state.addState(lhsState, rhsState, isAnalysisingUnstructured, subOp,
                        builder, &mergeRefusal);
}

LogicalResult PtrAnalysis::visitAddptrOnce(triton::AddPtrOp addptrOp,
                                           PtrState &state, const Location loc,
                                           OpBuilder &builder) {
  assert(state.isEmpty());

  PtrState ptrState;
  if (visitOperand(addptrOp.getPtr(), ptrState, addptrOp.getLoc(), builder)
          .failed()) {
    return failure();
  } else if (!ptrState.source) {
    LLVM_DEBUG(llvm::dbgs()
               << "No src ptr state when processing " << addptrOp << "\n");
  }

  PtrState offsetState;
  if (visitOperand(addptrOp.getOffset(), offsetState, addptrOp.getLoc(),
                   builder)
          .failed()) {
    return failure();
  }

  assert(ptrState.source && "ptr field should provide source / base pointer");

  // THE TENSOR RANKS ARE WHAT MUST AGREE; the state ranks part company as soon
  // as one side has split an axis, and addState below aligns them.
  assert(ptrState.tensorRank() == offsetState.tensorRank() &&
         "ptr and offset field should have the same rank");

  if (isAnalysisingUnstructured) {
    assert(enableMakeGatherScatterTensorPtr &&
           "isAnalysisingUnstructured should not be true when "
           "enableMakeGatherScatterTensorPtr is false");
  }

  // A WRAP MEETING A GATHER HAS TO BE PARKED HERE TOO. visitOperandAdd and
  // visitOperandMul both do this and this one did not, so `p % W` added to an
  // already-gathered pointer by a `tt.addptr` -- which is how a two-term
  // address is usually spelled -- lost the modulo instead of moving it into
  // the index. The address then came out one term short and the answer was
  // wrong, not refused.
  if (parkWrapOnTheGatheredAxis(ptrState, offsetState, addptrOp.getPtr(),
                                addptrOp.getOffset(),
                                enableMakeGatherScatterTensorPtr)
          .failed())
    return failure();

  return state.addState(ptrState, offsetState, isAnalysisingUnstructured,
                        addptrOp, builder, &mergeRefusal);
}

LogicalResult PtrAnalysis::visitOperandAddptr(triton::AddPtrOp addptrOp,
                                              PtrState &state,
                                              const Location loc,
                                              OpBuilder &builder) {
  mergeRefusal = {};
  if (visitAddptrOnce(addptrOp, state, loc, builder).succeeded())
    return success();
  if (mergeRefusal.why)
    lastRefusal = mergeRefusal.why;

  // A STEP THAT CANNOT MERGE IS UN-MINTED, NOT DROPPED. Returning the failure
  // stops this address being rewritten at all and the gather-scatter arm in
  // rewriteAddptrOp never sees it, so the shape falls two rungs instead of one.
  // Visiting again with BOTH of `x // K`'s slots off is exactly the flag-off
  // analysis, which reaches an index table for these -- suppressing only the
  // step left the split standing and the merge still had nothing to join.
  if (unmintDivision || !mergeRefusal.fromStep)
    return failure();
  unmintDivision = true;
  state = PtrState();
  auto retry = visitAddptrOnce(addptrOp, state, loc, builder);
  unmintDivision = false;
  return retry;
}

LogicalResult PtrAnalysis::visitOperandConstSplat(arith::ConstantOp op,
                                                  PtrState &state,
                                                  const Location loc,
                                                  OpBuilder &builder) {
  assert(state.isEmpty());
  // this condition is to handle cases where tt.broadcast and tt.splat are
  // folded
  auto attr = cast<DenseElementsAttr>(op.getValue());
  auto elementType = attr.getElementType();
  assert(attr.isSplat() && isa<IntegerType>(elementType));
  auto values = attr.getValues<IntegerAttr>();
  auto value = values[0].getValue();
  auto constAttr = builder.getIndexAttr(value.getSExtValue());
  auto constOp = arith::ConstantOp::materialize(builder, constAttr,
                                                builder.getIndexType(), loc);

  state.scalar = constOp;
  state.baseOffset = constOp.getResult();

  auto resultType = cast<ShapedType>(op.getResult().getType());
  for (size_t i = 0; i < resultType.getShape().size(); i++) {
    state.axes.push_back({builder.getIndexAttr(0),
                          builder.getIndexAttr(resultType.getShape()[i]),
                          builder.getIndexAttr(0), builder.getIndexAttr(0)});
  }

  return success();
}

LogicalResult PtrAnalysis::visitOperandMakeTPtr(tts::MakeTensorPtrOp makeTPtrOp,
                                                PtrState &state,
                                                const Location loc,
                                                OpBuilder &builder) {

  assert(state.isEmpty());
  state.source = makeTPtrOp.getBase();
  state.setAxes(makeTPtrOp.getMixedOffsets(), makeTPtrOp.getMixedSizes(),
                makeTPtrOp.getMixedStrides(), makeTPtrOp.getMixedShape());
  state.order = SmallVector<int32_t>(makeTPtrOp.getOrder());
  // AND THE TWO SLOTS THAT ARE NOT IN THE ARRAYS. Reading the op back has to
  // recover everything createTTSMakeTensorPtrOp put in it, or the state is a
  // DIFFERENT address than the op it was read from.
  if (Value carried = makeTPtrOp.getBaseOffset())
    state.baseOffset = carried;
  if (Value flat = makeTPtrOp.getFlatShape())
    state.flatShape = flat;

  return success();
}

LogicalResult PtrAnalysis::visitOperandForOp(scf::ForOp forOp, Value operand,
                                             PtrState &state,
                                             const Location loc,
                                             OpBuilder &builder) {

  auto it = llvm::find(forOp->getResults(), operand);
  auto index = std::distance(forOp->getResults().begin(), it);

  auto newState = getLoopResultPtrState(forOp, index);
  if (failed(newState)) {
    LLVM_DEBUG(forOp.emitWarning(
        "Rewrite for-op failed. Could not find PtrState returned by "
        "the loop."));
    return failure();
  }

  state = newState.value();
  return success();
}

LogicalResult PtrAnalysis::visitOperandIntToPtr(triton::IntToPtrOp op,
                                                PtrState &state,
                                                const Location loc,
                                                OpBuilder &builder) {
  state.source = op.getResult();
  return success();
}

LogicalResult PtrAnalysis::visitOperandBitcast(triton::BitcastOp op,
                                               PtrState &state,
                                               const Location loc,
                                               OpBuilder &builder) {
  auto resType = op.getResult().getType();
  if (isa<ShapedType>(resType)) {
    if (failed(visitOperand(op.getSrc(), state, loc, builder))) {
      return failure();
    }
    // A POINTER BITCAST MOVES NO ADDRESS, but it renames the UNIT every offset
    // is counted in, so crossing it multiplies the whole address expression by
    // the ratio -- and the SOURCE, whose pointee the descriptor will name.
    unsigned ratio = triton::ptrCastElementRatio(op);
    if (ratio == 0) {
      return refuse(
          op,
          "a pointer bitcast that widens an element would divide every offset");
    }
    if (ratio > 1) {
      // A GATHERED DIM IS NOT RESCALABLE HERE: its contribution is
      // offset * stride, and that offset is a per-element tensor that no
      // scalar factor multiplies (bitcast_keeps_the_chain.mlir @gathered_dim).
      for (uint64_t i = 0; i < state.axes.size(); i++) {
        if (!state.dimIsStructured(i)) {
          return refuse(
              op,
              "a pointer bitcast that rescales cannot cross a gathered dim");
        }
      }
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(op);
      OpFoldResult r = builder.getIndexAttr(ratio);
      // `(x mod W) * a == (x*a) mod (W*a)`, the identity mulState already uses.
      if (state.baseOffset)
        state.baseOffset = mulOFRs(state.baseOffset, r, loc, builder);
      if (state.flatShape)
        state.flatShape = mulOFRs(state.flatShape, r, loc, builder);
      for (auto &a : state.axes)
        for (auto *e : {&a.offset, &a.stride, &a.shape})
          *e = mulOFRs(*e, r, loc, builder);
    }
    if (state.source) {
      auto dstPointee =
          cast<triton::PointerType>(cast<ShapedType>(resType).getElementType())
              .getPointeeType();
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(op);
      state.source =
          triton::BitcastOp::create(
              builder, loc, triton::PointerType::get(dstPointee, 1),
              state.source)
              .getResult();
    }
    return success();
  }
  state.source = op.getResult();
  return success();
}

// A DATA INDEX THE SAME ALONG EACH ROW OF A CUT: elementwise arithmetic over loads a row cut [R, K] reads
// with stride 0 on K, flattened to [R*K], made again on [R] as the gather offset of the cut's row axis (the
// per-element chain dies). A mask's grain must hold whole rows, as divideIntoRows cuts.
static bool rowsOfLoadedIndex(Value operand, PtrState &state, OpBuilder &builder,
                              ArrayRef<int64_t> grain) {
  auto ty = dyn_cast<RankedTensorType>(operand.getType());
  Operation *top = operand.getDefiningOp();
  if (!ty || ty.getRank() != 1 || !top)
    return false;
  int64_t n = ty.getShape()[0], R = 0, K = 0;
  Attribute tileEnc;
  SmallVector<Operation *> chain;
  SmallVector<tensor::CollapseShapeOp> leaves;
  llvm::SmallPtrSet<Operation *, 32> seen;
  SmallVector<Value> stack{operand};
  while (!stack.empty()) {
    Value v = stack.pop_back_val();
    if (!isa<RankedTensorType>(v.getType()))
      continue;
    Operation *d = v.getDefiningOp();
    if (!d)
      return false;
    if (!seen.insert(d).second)
      continue;
    if (auto c = dyn_cast<arith::ConstantOp>(d)) {
      if (!isa<SplatElementsAttr>(c.getValue()))
        return false;
      continue;
    }
    if (auto col = dyn_cast<tensor::CollapseShapeOp>(d)) {
      auto ld = col.getSrc().getDefiningOp<tts::LoadOp>();
      auto mk = ld ? ld.getPtr().getDefiningOp<tts::MakeTensorPtrOp>() : nullptr;
      if (!ld || ld->getNumOperands() != 1 || !mk || mk.getSizes().size() != 2 ||
          !mk.getStrides().empty() || !mk.getOffsets().empty() || !mk.getShape().empty() ||
          mk.getFlatShape() || mk.getStaticStrides()[1] != 0 ||
          mk.getStaticShape()[0] != 0 || mk.getStaticShape()[1] != 0)
        return false;
      if (auto step = mk.getStaticStep())
        if (llvm::any_of(*step, [](int64_t s) { return s != 0; }))
          return false;
      int64_t r = mk.getSizes()[0], k = mk.getSizes()[1];
      if (r * k != n || (R && (r != R || k != K)))
        return false;
      R = r, K = k;
      tileEnc = cast<RankedTensorType>(mk.getType()).getEncoding();
      leaves.push_back(col);
      continue;
    }
    if (!isa<arith::ArithDialect>(d->getDialect()) || d->getNumRegions() ||
        !OpTrait::hasElementwiseMappableTraits(d) || d->getBlock() != top->getBlock())
      return false;
    for (Value r : d->getResults()) {
      auto rt = dyn_cast<RankedTensorType>(r.getType());
      if (!rt || rt.getShape() != ty.getShape())
        return false;
    }
    chain.push_back(d);
    for (Value o : d->getOperands())
      stack.push_back(o);
  }
  if (leaves.empty() || R < 2 || K < 2 || (!grain.empty() && grain[0] % K != 0))
    return false;
  Attribute rowsEnc = tileEnc ? triton::axisEncoding(tileEnc, 2, 0) : Attribute();
  if (tileEnc && !rowsEnc)
    return false;
  auto rowsOf = [&](Type elem) { return RankedTensorType::get({R}, elem, rowsEnc); };
  IRMapping map;
  for (auto col : leaves) {
    if (map.contains(col.getResult()))
      continue;
    auto ld = col.getSrc().getDefiningOp<tts::LoadOp>();
    auto mk = ld.getPtr().getDefiningOp<tts::MakeTensorPtrOp>();
    Operation *nmk = builder.clone(*mk);
    nmk->setAttr("sizes", builder.getDenseI64ArrayAttr({R}));
    nmk->setAttr("static_strides", builder.getDenseI64ArrayAttr({mk.getStaticStrides()[0]}));
    nmk->setAttr("static_offsets", builder.getDenseI64ArrayAttr({mk.getStaticOffsets()[0]}));
    nmk->setAttr("static_shape", builder.getDenseI64ArrayAttr({0}));
    if (mk.getStaticStep())
      nmk->removeAttr("static_step");
    nmk->getResult(0).setType(rowsOf(cast<RankedTensorType>(mk.getType()).getElementType()));
    Operation *nld = builder.clone(*ld);
    nld->setOperand(0, nmk->getResult(0));
    nld->getResult(0).setType(rowsOf(cast<RankedTensorType>(ld.getType()).getElementType()));
    map.map(col.getResult(), nld->getResult(0));
  }
  llvm::sort(chain, [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  for (Operation *op : chain) {
    for (Value o : op->getOperands()) {
      auto c = o.getDefiningOp<arith::ConstantOp>();
      auto a = c ? dyn_cast<SplatElementsAttr>(c.getValue()) : nullptr;
      if (!a || map.contains(o))
        continue;
      auto rt = rowsOf(a.getElementType());
      map.map(o, arith::ConstantOp::create(builder, c.getLoc(), rt,
                                           DenseElementsAttr::get(rt, a.getSplatValue<Attribute>())));
    }
    Operation *cl = builder.clone(*op, map);
    for (Value r : cl->getResults())
      r.setType(rowsOf(cast<RankedTensorType>(r.getType()).getElementType()));
  }
  state = PtrState();
  state.axes = {{map.lookup(operand), builder.getIndexAttr(R), builder.getIndexAttr(1),
                 builder.getIndexAttr(0)},
                {builder.getIndexAttr(0), builder.getIndexAttr(K), builder.getIndexAttr(0),
                 builder.getIndexAttr(0)}};
  state.split = {2};
  return true;
}

LogicalResult PtrAnalysis::visitOperand(Value operand, PtrState &state,
                                        const Location loc,
                                        OpBuilder &builder) {
  if (isAnalysisingUnstructured) {
    assert(enableMakeGatherScatterTensorPtr &&
           "isAnalysisingUnstructured should not be true when "
           "enableMakeGatherScatterTensorPtr is false");
  }
  // Not using knownPtrs when isAnalysisingUnstructured is true.
  // This is because we are analyzing unstructured state, the data in knownPtrs
  // is not valid for unstructured state.
  if (!isAnalysisingUnstructured &&
      knownPtrs.find(operand) != knownPtrs.end()) {
    state = knownPtrs.lookup(operand);
    return success();
  }

  if (isa<IntegerType>(operand.getType())) {
    OpBuilder::InsertionGuard guard(builder);
    if (!isa<BlockArgument>(operand) && operand.getDefiningOp()) {
      builder.setInsertionPointAfter(operand.getDefiningOp());
    }
    auto castOp = arith::IndexCastOp::create(builder, loc,
                                             builder.getIndexType(), operand);
    state.scalar = castOp.getResult();
    return success();
  } else if (isa<IndexType>(operand.getType())) {
    state.scalar = operand;
    return success();
  }

  if (isa<triton::PointerType>(operand.getType())) {
    // A scalar pointer can either be produced by AddPtrOp or a block
    // argument
    if (auto op = operand.getDefiningOp()) {
      if (auto addPtrOp = dyn_cast<triton::AddPtrOp>(op)) {
        return visitOperandAddptr(cast<triton::AddPtrOp>(op), state, loc,
                                  builder);
      } else if (auto castOp = dyn_cast<triton::BitcastOp>(op)) {
        return visitOperandBitcast(castOp, state, loc, builder);
      } else if (auto intToPtrOp = dyn_cast<triton::IntToPtrOp>(op)) {
        return visitOperandIntToPtr(intToPtrOp, state, loc, builder);
      } else if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        state.source = operand;
        return success();
      } else {
        return refuse(op, "Unexpected defining op for triton pointer operand");
      }
    } else {
      state.source = operand;
      return success();
    }
  }

  // A layout conversion changes where a tensor's elements sit, never what they are:
  // for an address it is the identity, so the analysis looks through it.
  if (auto cvt = operand.getDefiningOp<triton::gpu::ConvertLayoutOp>()) {
    return visitOperand(cvt.getSrc(), state, loc, builder);
  }
  if (auto op = operand.getDefiningOp<arith::AddIOp>()) {
    return visitOperandAdd(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<tts::MakeTensorPtrOp>()) {
    return visitOperandMakeTPtr(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<arith::DivSIOp>()) {
    return visitOperandDiv(op, op.getLhs(), op.getRhs(), op.getResult(), state,
                           loc, builder);
  } else if (auto op = operand.getDefiningOp<arith::SubIOp>()) {
    return visitOperandSub(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<arith::MulIOp>()) {
    return visitOperandMul(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<triton::MakeRangeOp>()) {
    return visitOperandMakeRange(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<triton::BroadcastOp>()) {
    return visitOperandBroadcast(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<triton::SplatOp>()) {
    return visitOperandSplat(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<triton::ExpandDimsOp>()) {
    return visitOperandExpandDims(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<triton::BitcastOp>()) {
    return visitOperandBitcast(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<triton::AddPtrOp>()) {
    return visitOperandAddptr(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<arith::ConstantOp>()) {
    return visitOperandConstSplat(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<arith::RemSIOp>()) {
    return visitOperandRem(op, op.getLhs(), op.getRhs(), op.getResult(), state,
                           loc, builder);
  } else if (auto op = operand.getDefiningOp<arith::AndIOp>()) {
    return visitOperandAnd(op, state, loc, builder);
  } else if (isa_and_nonnull<arith::RemUIOp, arith::DivUIOp>(
                 operand.getDefiningOp())) {
    return visitOperandUnsigned(operand.getDefiningOp(), state, loc, builder);
  } else if (auto op = operand.getDefiningOp<arith::ExtSIOp>()) {
    return visitOperandExtSI(op, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<arith::MinSIOp>()) {
    return visitOperandClamp(op, /*isMin=*/true, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<arith::MaxSIOp>()) {
    return visitOperandClamp(op, /*isMin=*/false, state, loc, builder);
  } else if (auto op = operand.getDefiningOp<scf::ForOp>()) {
    return visitOperandForOp(op, operand, state, loc, builder);
  } else if (!operand.getDefiningOp()) {
    if (!knownPtrs.contains(operand)) {
      return failure();
    }

    // This operand must be an iter-arg of an inner-loop in a multiple-level
    // nested loop, which means its PtrState must have already been populated
    // during rewriteForOp of the parent loop.
    state = knownPtrs[operand];
    return success();
  } else {
    LLVM_DEBUG(llvm::dbgs()
               << "PtrAnalysis: encountered addptr operand produced by an "
                  "unsupported operation: "
               << operand);

    if (!enableMakeGatherScatterTensorPtr) {
      LLVM_DEBUG(llvm::dbgs()
                 << "PtrAnalysis: failed to rebuild as unsupported op\n");
      return failure();
    }
    if (!unmintDivision && splitSteppedAxes && !splitCrossesLoop &&
        rowsOfLoadedIndex(operand, state, builder, maskGrain))
      return success();
    return recordDemotion(Demoted::Other,
                          state.rebuildAsUnsupportedOp(operand), operand);
  }
}

// THE MASK IS READ WHERE THE ADDRESS IS DECIDED, not where it is used. Parsing
// it costs ops -- MaskState::parse takes a builder and mints arithmetic for a
// dynamic bound -- so the speculative parse builds into a scratch module that
// is dropped before anything else sees it. Only "is this bound a constant"
// survives.
void PtrAnalysis::noteUnsplittableAxes(triton::AddPtrOp op) {
  unsplittableAxes.clear();
  maskGrain.clear();
  splitCrossesLoop = false;
  auto tensorTy = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!tensorTy)
    return;
  unsplittableAxes.assign(tensorTy.getRank(), false);
  maskGrain.assign(tensorTy.getRank(), 0);

  SmallVector<Value> masks;
  SmallVector<Value> worklist{op.getResult()};
  llvm::SmallPtrSet<Operation *, 8> seen;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    for (Operation *user : v.getUsers()) {
      if (!seen.insert(user).second)
        continue;
      if (auto load = dyn_cast<triton::LoadOp>(user)) {
        if (load.getMask())
          masks.push_back(load.getMask());
      } else if (auto store = dyn_cast<triton::StoreOp>(user)) {
        if (store.getMask())
          masks.push_back(store.getMask());
      } else if (isa<tts::GetStructuredStateOp>(user)) {
        // AND A POINTER THAT CROSSES AN scf BOUNDARY MAY NOT SPLIT AT ALL.
        // get_structured_state counts its results from the TYPE -- the loop's
        // iter-args are built before any state exists -- so a split state has
        // more components than the op has results, and the rewrite of the loop
        // is already committed by the time anything notices.
        splitCrossesLoop = true;
      } else if (isa<triton::AddPtrOp, triton::BroadcastOp,
                     triton::ExpandDimsOp>(user)) {
        // The pointer travels; the access that reads it is what carries a mask.
        worklist.push_back(user->getResult(0));
      }
    }
  }
  if (masks.empty())
    return;

  OwningOpRef<ModuleOp> scratch = ModuleOp::create(op.getLoc());
  OpBuilder scratchBuilder(scratch->getBodyRegion());
  for (Value mask : masks) {
    mlir::triton::MaskState mstate(useUnsafeMaskForRun);
    // A MASK NOBODY CAN READ CONSTRAINS NOTHING HERE because the access is
    // refused on it anyway; one that is not a box leaves no grain at all.
    if (mstate.parseMask(mask, op.getLoc(), scratchBuilder).failed())
      continue;
    for (uint64_t i = 0; i < maskGrain.size(); i++) {
      if (!mstate.getUnstructuredMasks().empty() || i >= mstate.dims.size()) {
        maskGrain[i] = 1;
        continue;
      }
      maskGrain[i] = std::gcd(maskGrain[i], knownDivisorOFR(mstate.dims[i]));
      if (mstate.hasLows() && i < mstate.lows.size())
        maskGrain[i] = std::gcd(maskGrain[i], knownDivisorOFR(mstate.lows[i]));
    }
    for (uint64_t i = 0; i < unsplittableAxes.size(); i++) {
      if (i < mstate.dims.size() && !getConstantIntValue(mstate.dims[i]))
        unsplittableAxes[i] = true;
      if (mstate.hasLows() && i < mstate.lows.size() &&
          !getConstantIntValue(mstate.lows[i]))
        unsplittableAxes[i] = true;
    }
  }
}

// A WRAP THE AXIS WALKS IN WHOLE LAPS FROM A LAP BOUNDARY IS A BROADCAST: `(off + i*s)
// mod W` over n = laps * W/s, with W | off (a runtime off too), is `(i*s) mod W`, one lap
// repeated -- [laps at stride 0, W/s at s], one transfer, where a wrap left on the axis is a DMA piece a lap (or an index
// table past MAX_WRAP_PIECES). refineStateAxis cuts it; last axes first, so the
// indices still to visit do not move.
void PtrAnalysis::cutWholeLaps(PtrState &st, OpBuilder &builder) {
  if (!st.isStructured() || st.isBlockPtr() || st.flatShape)
    return;
  for (int32_t t = st.tensorRank() - 1; t >= 0; t--) {
    auto [b, e] = st.axisRange(t);
    for (int32_t d = e - 1; d >= (int32_t)b; d--) {
      auto w = getConstantIntValue(st.axes[d].shape);
      auto n = getConstantIntValue(st.axes[d].size);
      auto s = getConstantIntValue(st.axes[d].stride);
      if (!w || !n || !s || *w <= 0 || *s <= 0 || *w % *s != 0 || st.stepOf(d))
        continue;
      int64_t lap = *w / *s;
      if (lap <= 1 || *n <= lap || *n % lap != 0 || !dividesOFR(st.axes[d].offset, *w) ||
          !nonNegativeOFR(st.axes[d].offset))
        continue;
      // A wrapped axis adds (off + i*s) mod W: an offset W divides is 0 there.
      st.axes[d].offset = builder.getIndexAttr(0);
      (void)refineStateAxis(st, t, d, lap, builder);
    }
  }
}

LogicalResult PtrAnalysis::rewriteAddptrOp(triton::AddPtrOp op) {
  OpBuilder builder(op);

  noteUnsplittableAxes(op);
  llvm::scope_exit clearAxes([&] {
    unsplittableAxes.clear();
    maskGrain.clear();
  });

  PtrState state;
  if (visitOperandAddptr(op, state, op.getLoc(), builder).failed()) {
    // The visit named it if it could; leaving lastRefusal alone lets the
    // deepest name reach the access, which is what rewriteOp parks.
    return failure();
  }


  cutWholeLaps(state, builder);
  knownPtrs[op.getResult()] = state;

  if (isa<RankedTensorType>(op.getPtr().getType())) {
    if (state.isStructured()) {
      auto maketptrOp = state.createTTSMakeTensorPtrOp(builder, op.getLoc(),
                                                       op.getType());
      ptrMap.map(op.getResult(), maketptrOp.getResult());
    } else if (enableMakeGatherScatterTensorPtr && !state.flatShape) {
      PtrState unstructuredState;
      // Switch to unstructured state analysis to create offsets and strides
      // for the non-structured dimension.
      // NOTE: this is the only place where we switch to unstructured state
      // analysis.
      isAnalysisingUnstructured = true;
      // Visit the operand again to calculate the offsets and strides for the
      // unstructured state.
      LogicalResult result =
          visitOperandAddptr(op, unstructuredState, op.getLoc(), builder);
      // Switch back to structured state analysis.
      isAnalysisingUnstructured = false;
      if (result.failed()) {
        return refuse(
            op, "Failed to analyze ptr of tt.addptr for unstructured state");
      }
      if (state.mergeUnstructuredState(unstructuredState, op, &mergeRefusal)
              .failed()) {
        if (mergeRefusal.why)
          lastRefusal = mergeRefusal.why;
        return refuse(op, "Failed to merge unstructured state for tt.addptr");
      }
      // The 1-D index table is the gather pointer's form, not the analysis's: it is
      // built from a copy, and knownPtrs keeps the merged state with its table at
      // the tile's rank -- a later expand_dims, broadcast or addptr of this pointer
      // analyses with it.
      PtrState forPtr = state;
      forPtr.collapseGatherOffsetTo1D(builder, op.getLoc());
      demotionCounts.mergedIntoGather++;
      auto maketptrOp =
          forPtr.createTTSMakeGatherScatterTensorPtrOp(builder, op.getLoc());
      knownPtrs[op.getResult()] = state;
      ptrMap.map(op.getResult(), maketptrOp.getResult());
    } else {
      // THE STATE IS NOT STRUCTURED AND THE GATHER ARM IS CLOSED -- either the
      // flag is off, or a sum wrap makes the index table meaningless.
      lastRefusal = state.flatShape
                        ? "the state is unstructured under a sum wrap"
                        : "the state is unstructured and gather/scatter is off";
      return failure();
    }
  } else {
    // record the ptr as we have visited and built up the state for this scalar
    // pointer, which may be used by rewriteForOp later.
    ptrMap.map(op.getResult(), op.getResult());
  }
  return success();
}

// Only a pointer broadcast: an integer one is an offset some addptr consumes,
// and it is handled there. A broadcast adds no offset, so a structured source
// stays structured and there is no gather arm to mirror.
LogicalResult PtrAnalysis::rewriteStride0PtrOp(Operation *op) {
  // OFFERED EVERY OP, and these three declines are the whole set: not a pointer
  // tensor, visitOperand cannot read it, the state is not structured. None of
  // what survives adds an offset, so a structured source stays structured.
  auto res = op->getResult(0);
  auto resType = dyn_cast<RankedTensorType>(res.getType());
  if (!resType || !isa<triton::PointerType>(resType.getElementType())) {
    return failure();
  }

  OpBuilder builder(op);
  PtrState state;
  if (visitOperand(res, state, op->getLoc(), builder).failed()) {
    return failure();
  }


  knownPtrs[res] = state;

  if (!state.isStructured()) {
    return refuse(op, "stride-0 op on an unstructured pointer, leaving it");
  }

  auto maketptrOp =
      state.createTTSMakeTensorPtrOp(builder, op->getLoc(), res.getType());
  ptrMap.map(res, maketptrOp.getResult());
  return success();
}

// A structured source is re-made in the conversion's layout like any stride-0 op
// (visitOperand sees through the conversion). A gathered one is what that path
// refuses, and it needs nothing re-made: the conversion changes no shape and moves
// no address, so the access behind it takes the same gather pointer.
LogicalResult
PtrAnalysis::rewriteConvertLayoutOp(triton::gpu::ConvertLayoutOp op) {
  Value src = op.getSrc();
  auto known = knownPtrs.find(src);
  if (known == knownPtrs.end() || known->second.isStructured())
    return rewriteStride0PtrOp(op);
  Value tptr = ptrMap.lookupOrNull(src);
  if (!tptr || !triton::isPtrTypeLike(op.getType()))
    return failure();
  PtrState state = known->second;
  knownPtrs[op.getResult()] = state;
  ptrMap.map(op.getResult(), tptr);
  return success();
}

static bool isPointerType(Type t) {
  if (auto tensor = llvm::dyn_cast<RankedTensorType>(t)) {
    return isa<triton::PointerType>(tensor.getElementType());
  }
  return isa<triton::PointerType>(t);
}

FailureOr<PtrState> PtrAnalysis::getLoopInitArgPtrState(scf::ForOp forOp,
                                                        size_t index) {
  auto ptr = forOp.getInitArgs()[index];

  // If the pointer into the scf.for was defined by tts.get_structured_state,
  // we can get the pointer state from the original pointer (the op's input):
  //
  // %ptr, %offset_1, %offset_2,..., %stride_1, %stride_2,... =
  // tts.get_structured_state %original
  // scf.for ... (%ptr) {...}
  if (auto getStateOp = ptr.getDefiningOp<tts::GetStructuredStateOp>()) {
    auto originalPtr = getStateOp->getOperand(0);
    if (knownPtrs.count(originalPtr)) {
      return knownPtrs[originalPtr];
    }
  }

  // For nested loops scenarios, a pointer in init-args can be returned from
  // another loop of the same level:
  // e.g.:
  // clang-format off
  //  %22:2 = scf.for %arg4 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg5 = %11, %arg6 = %15) -> (tensor<2x2x!tt.ptr<f32>>, tensor<2x2x!tt.ptr<f32>>)  : i32 {
  //    %23 = scf.for %arg7 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg8 = %arg5) -> (tensor<2x2x!tt.ptr<f32>>)  : i32 {
  //      %26 = tt.addptr %arg8, %17 : tensor<2x2x!tt.ptr<f32>>, tensor<2x2xi32>
  //      scf.yield %26 : tensor<2x2x!tt.ptr<f32>>
  //    }
  //    %24:2 = scf.for %arg7 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg8 = %23, %arg9 = %arg6) -> (tensor<2x2x!tt.ptr<f32>>, tensor<2x2x!tt.ptr<f32>>)  : i32 {
  //      %26 = tt.load %arg8 : tensor<2x2x!tt.ptr<f32>>
  //      %27 = tt.addptr %arg8, %19 : tensor<2x2x!tt.ptr<f32>>, tensor<2x2xi32>
  //      ...
  //    }
  //    ...
  //  }
  // clang-format on
  // Notice %arg8 = %23 comes from the return value of the first loop.
  if (auto forOp = ptr.getDefiningOp<scf::ForOp>()) {
    return getLoopResultPtrState(forOp, index);
  }

  // If the pointer isn't defined by tts.get_structured_state nor another loop,
  // it means the current pointer is an iterarg of the outer loop.
  // In such cases, the outer loops would have already set up the PtrState for
  // us already.
  //
  // scf.for iterargs(%ptr = %init_arg) {
  //    scf.for iterargs(%ptr1 = %ptr) {  <--- we're dealing with `%ptr1` here.
  //          ...
  //    }
  // }
  if (knownPtrs.count(ptr)) {
    assert(!ptr.getDefiningOp() && "Expect the ptr to be an iterarg");
    return knownPtrs[ptr];
  }

  return failure();
}

PtrState PtrAnalysis::reconcileLoopPtrState(
    scf::ForOp forOp, size_t iterArgIndex, const PtrState &state,
    llvm::function_ref<Value(scf::ForOp op, size_t)> getReplacementVal) {
  PtrState newState = state;
  int cnt = iterArgIndex + 1;
  if (newState.getRank() == 0) {
    assert(newState.scalar);
    // for scalar pointers, the scalar contains the offset and is the only
    // relevant newState that could be updated by the loop.
    newState.scalar = getReplacementVal(forOp, cnt);
  } else {
    for (auto &a : newState.axes)
      a.offset = getReplacementVal(forOp, cnt++);

    for (auto &a : newState.axes)
      a.stride = getReplacementVal(forOp, cnt++);

    // THE THIRD COMPONENT, in the order rewriteGetStructuredStateOp pushed it.
    // A rank>0 state always has strides, so it always has this slot.
    newState.baseOffset = getReplacementVal(forOp, cnt++);

    // AND `scalar` IS THE SAME NUMBER, so it has to be the same iteration's.
    // It is set only where the state describes ONE value, and after the loop
    // advances that value it IS the new base offset. Left behind it names the
    // pre-loop iteration, and mulState scales the updated side by it.
    if (newState.scalar)
      newState.scalar = stateStandsStill(state)
                            ? cast<Value>(newState.baseOffset)
                            : Value();
  }

  return newState;
}

FailureOr<PtrState> PtrAnalysis::getLoopIterArgPtrState(scf::ForOp forOp,
                                                        size_t index) {
  auto state = getLoopInitArgPtrState(forOp, index);
  if (failed(state)) {
    return failure();
  }

  if (!state->isStructured()) {
    // Skip if the loop init arg is not structured.
    return failure();
  }

  return reconcileLoopPtrState(
      forOp, index, state.value(),
      [](scf::ForOp op, size_t index) { return op.getRegionIterArg(index); });
}

FailureOr<PtrState> PtrAnalysis::getLoopResultPtrState(scf::ForOp forOp,
                                                       size_t index) {
  auto state = getLoopInitArgPtrState(forOp, index);
  if (failed(state)) {
    return failure();
  }

  if (!state->isStructured()) {
    // Skip if the loop init arg is not structured.
    return failure();
  }
  return reconcileLoopPtrState(
      forOp, index, state.value(),
      [](scf::ForOp op, size_t index) { return op->getResult(index); });
}

LogicalResult PtrAnalysis::rewriteForOp(scf::ForOp op) {
  for (auto [i, arg] : llvm::enumerate(op.getRegionIterArgs())) {
    if (!maybeStructuredArgs.contains(arg)) {
      continue;
    }

    auto state = getLoopIterArgPtrState(op, i);
    if (failed(state)) {
      // Because the maybeStructuredArgs may contain values that are not
      // considered structured by PtrAnalysis, failing to retrieve the PtrState
      // should not fail the rewrite process.
      // We emit an error for diagnostics and debugging purposes.
      LLVM_DEBUG(op->emitWarning(
          "Rewrite for-op failed. Could not find PtrState for iter-arg index " +
          std::to_string(i)));
      continue;
    }
    // Skip when no structured dimension exists
    if (state->noStructuredDimExists())
      continue;

    // Save the current init arg's PtrState. NOT SETTLED HERE ANY MORE: the
    // base offset is a carried component now, so by this point it IS the
    // loop's block argument -- folding it onto an axis would build an
    // `arith.addi` outside the loop from a value defined inside it. The
    // make_tptr at the top of the body settles it where it is legal to.
    knownPtrs[arg] = state.value();

    // For tensors of pointers, create a tts.make_tptr at the beginning of the
    // loop body that correspond to this region iter arg. In case it is used
    // by tt.load/tt.store in the loop body before pointer updates, this will
    // make sure rewriteLoadOp/rewriteStoreOp can use the analysis result.
    // E.g., given the following input (%tensor_of_ptr is a block arg):
    // scf.for (%tensor_of_ptr) {
    //   %data = tt.load %tensor_of_ptr
    //   // more operations to update %tensor_of_ptr
    // }
    // We may produce the following output:
    // scf.for (%base_ptr, %stride, %offset) {
    //   %tensor_of_ptr = tts.make_tptr(%base_ptr, %stride, %offset)
    //   %data = tts.load %tensor_of_ptr
    //   // more operations to update %offset
    // }
    // If %tensor_of_ptr is not used (i.e., %tensor_of_ptr is updated before
    // used in the original IR), canonicalization removes it -- but ONLY while
    // it stays in one loop, as above. Handed from loop to loop (an inner loop's
    // init, or a sibling loop's, taking the previous loop's result) no single
    // scf.for ever sees an unused end and its iter-arg folder never fires. That
    // shape needs `--remove-dead-values`; see test/.../dead_ptr_iterargs.mlir.

    // For scalar pointers, there is no need to create a tts.addptr at the
    // beginning of the loop body. We don't lower tt.load and tt.store on
    // scalars in this pass; pointer arithmetics can also just use the
    // original pointer.
    // Note that there can be tensor of indices in iter-arg, so we only create
    // the make_tensor_ptr op when the arg is of pointer type.
    if (isPointerType(arg.getType())) {
      if (state->getRank() != 0) {
        OpBuilder builder(op.getRegion());
        auto maketptrOp =
            state->createTTSMakeTensorPtrOp(builder, op.getLoc(), arg.getType());
        ptrMap.map(arg, maketptrOp.getResult());
      }
    }
  }

  // Recursively rewrite the inner ops
  if (rewriteOp(op).failed()) {
    return refuse(op, "update loop body failed when rewriting for op");
  }

  return success();
}

LogicalResult
PtrAnalysis::rewriteGetStructuredStateOp(tts::GetStructuredStateOp op) {
  auto tritonValue = op->getOperand(0);

  // If this triton value isn't known, it means PtrAnalysis has failed to
  // analyze this pointer. In such cases, simply remap all uses of the
  // structured value back to its original triton value.
  if (!knownPtrs.contains(tritonValue)) {
    LLVM_DEBUG(op.emitRemark(
        "Rewrite GetStructuredStateOp failed. Could not find PtrState."));
    op.getResult(0).replaceAllUsesWith(tritonValue);
    return failure();
  }

  tts::PtrState state = knownPtrs[tritonValue];
  if (!state.isStructured()) {
    LLVM_DEBUG(op.emitRemark(
        "Rewrite GetStructuredStateOp failed. PtrState is not structured."));
    op.getResult(0).replaceAllUsesWith(tritonValue);
    return failure();
  }
  Value remappedValue =
      ptrMap.contains(tritonValue) ? ptrMap.lookup(tritonValue) : tritonValue;

  SmallVector<Value> replacements{remappedValue};
  OpBuilder builder(op);

  if (state.getRank() == 0) {
    // For scalar pointers, the scalar contains the offset and is the only
    // relevant state that could be updated by the loop.
    if (state.scalar) {
      replacements.push_back(state.scalar);
    } else {
      // This operand is a pointer directly from the kernel arguments.
      // Use offset 0.
      assert(!tritonValue.getDefiningOp());
      replacements.push_back(arith::ConstantOp::create(
          builder, op.getLoc(), builder.getIndexAttr(0)));
    }
  } else {
    for (auto [j, s] : llvm::enumerate(state.offsetsOf())) {
      auto sIntAttr = getIntAttr(s);
      if (sIntAttr) {
        auto constOp = arith::ConstantOp::create(
            builder, op.getLoc(), builder.getIndexAttr(sIntAttr.value()));
        replacements.push_back(constOp.getResult());
      } else {
        replacements.push_back(cast<Value>(s));
      }
    }

    for (auto [j, s] : llvm::enumerate(state.stridesOf())) {
      auto sIntAttr = getIntAttr(s);
      if (sIntAttr) {
        auto constOp = arith::ConstantOp::create(
            builder, op.getLoc(), builder.getIndexAttr(sIntAttr.value()));
        replacements.push_back(constOp.getResult());
      } else {
        replacements.push_back(cast<Value>(s));
      }
    }
    // THE THIRD COMPONENT, and zero when the state has none: the count comes
    // from the type, so the op always has the slot even where the pointer
    // never leaves the wrap.
    if (tts::GetStructuredStateOp::getBaseOffsetSegmentSize(
            tritonValue.getType())) {
      replacements.push_back(
          state.baseOffset
              ? getValueOrCreateConstantIndexOp(builder, op.getLoc(),
                                                state.baseOffset)
              : arith::ConstantOp::create(builder, op.getLoc(),
                                          builder.getIndexAttr(0))
                    .getResult());
    }
  }

  // A SPLIT STATE HAS MORE COMPONENTS THAN THIS OP HAS RESULTS. The result
  // count comes from the TYPE -- one offset and one stride per TENSOR axis --
  // and splitting an axis grows the STATE's rank alone, so a pointer that
  // crosses an scf boundary with a split axis arrives here with a mismatch.
  // Refusing is the whole answer available today: rewriteForOp reads these
  // results positionally, so handing it a different count is not a repair.
  // This used to reach replaceAllUsesWith and abort inside MLIR.
  if (replacements.size() != op->getNumResults()) {
    LLVM_DEBUG(op.emitRemark("Rewrite GetStructuredStateOp failed. The state "
                             "has more components than the op has results, "
                             "which is a split axis crossing this boundary."));
    lastRefusal = "a split axis crosses a loop boundary, and "
                  "get_structured_state counts its results by the tensor";
    op.getResult(0).replaceAllUsesWith(tritonValue);
    return failure();
  }
  op->replaceAllUsesWith(replacements);
  op->erase();
  return success();
}

// The mask's per-axis lower bounds as tts.load/store carry them. A LOW IS A BOX
// END LIKE A DIM and those ops now take it static OR dynamic, so nothing here
// has to be a constant -- a padded convolution's `i - PAD + h` is a value.
static SmallVector<OpFoldResult>
maskLows(const mlir::triton::MaskState &mstate) {
  SmallVector<OpFoldResult> lows;
  if (mstate.hasLows())
    lows.assign(mstate.lows.begin(), mstate.lows.end());
  return lows;
}

// THE TILE A POINTER WALKS, whichever of the two spellings it wears:
// make_tptr is a tensor OF pointers, make_gather_scatter_tptr a pointer TO a
// tensor, and a split has to be folded back through both.
static std::optional<ArrayRef<int64_t>> tileShapeOf(Value ptr) {
  if (auto t = dyn_cast<RankedTensorType>(ptr.getType()))
    return t.getShape();
  if (auto p = dyn_cast<triton::PointerType>(ptr.getType()))
    if (auto t = dyn_cast<RankedTensorType>(p.getPointeeType()))
      return t.getShape();
  return std::nullopt;
}

// A SPLIT AXIS PARTS THE TWO RANKS, and this puts them back together. The
// grouping is derivable from the two shapes alone -- consecutive state axes
// multiply up to one tensor extent -- so neither op has to carry the state.
static std::optional<SmallVector<ReassociationIndices>>
reassociationBetween(ArrayRef<int64_t> stateShape, ArrayRef<int64_t> tensor) {
  SmallVector<ReassociationIndices> re;
  int64_t g = 0;
  for (int64_t want : tensor) {
    ReassociationIndices grp;
    int64_t prod = 1;
    do {
      if (g >= (int64_t)stateShape.size())
        return std::nullopt;
      prod *= stateShape[g];
      grp.push_back(g++);
    } while (prod < want);
    if (prod != want)
      return std::nullopt;
    re.push_back(grp);
  }
  return g == (int64_t)stateShape.size() ? std::optional(re) : std::nullopt;
}

// THE MASK IS PER TENSOR AXIS AND THE TILE IS PER STATE AXIS, and a split parts
// them. `m` masked elements of an axis cut into [c1, ..., cr] is a box exactly
// when the product of the inner extents divides m; otherwise the masked region
// is ragged across the cut and no per-axis bound says it. A runtime m is the
// same box when the IR proves the division exact.
static std::optional<SmallVector<OpFoldResult>>
spreadOverSplit(ArrayRef<OpFoldResult> perAxis, ArrayRef<int64_t> tile,
                ArrayRef<ReassociationIndices> re, bool isBound,
                OpBuilder &builder, Location loc) {
  SmallVector<OpFoldResult> out;
  if (perAxis.size() != re.size())
    return std::nullopt;
  for (auto [t, group] : llvm::enumerate(re)) {
    if (group.size() == 1) {
      out.push_back(perAxis[t]);
      continue;
    }
    int64_t inner = 1;
    for (size_t j = 1; j < group.size(); j++)
      inner *= tile[group[j]];
    if (!dividesOFR(perAxis[t], inner))
      return std::nullopt;
    out.push_back(divideExactly(perAxis[t], inner, loc, builder));
    for (size_t j = 1; j < group.size(); j++)
      out.push_back(builder.getIndexAttr(isBound ? tile[group[j]] : 0));
  }
  return out;
}

// A value in the tensor's shape -- a stored value, an elementwise mask -- put onto the split tile,
// the inverse of the collapse that folds a split load back to its value.
static Value expandOntoTile(OpBuilder &builder, Location loc, Value v,
                            ArrayRef<int64_t> tile,
                            ArrayRef<ReassociationIndices> re) {
  auto t = cast<RankedTensorType>(v.getType());
  auto type = RankedTensorType::get(tile, t.getElementType(),
                                    triton::encodingReplacing(t, tile));
  return tensor::ExpandShapeOp::create(builder, loc, type, v, re).getResult();
}

// `v mod k` WHEN THE STRUCTURE SAYS IT, in [0, k): constants, sums and
// differences of known residues, a product with a factor `k` divides, and the
// casts that keep the value.
static std::optional<int64_t> residueOf(Value v, int64_t k, unsigned depth = 0) {
  if (!v || depth > 8)
    return std::nullopt;
  auto norm = [&](int64_t x) { return ((x % k) + k) % k; };
  if (auto c = getConstantIntValue(v))
    return norm(*c);
  if (auto c = triton::constantIntOrSplat(v))
    return norm(*c);
  if (dividesValue(v, k))
    return 0;
  Operation *def = v.getDefiningOp();
  if (!def)
    return std::nullopt;
  if (std::optional<bool> keeps = widthChangeKeepsValue(def))
    return *keeps ? residueOf(def->getOperand(0), k, depth + 1) : std::nullopt;
  if (isa<triton::SplatOp>(def))
    return residueOf(def->getOperand(0), k, depth + 1);
  if (isa<arith::AddIOp, arith::SubIOp>(def)) {
    auto a = residueOf(def->getOperand(0), k, depth + 1);
    auto b = residueOf(def->getOperand(1), k, depth + 1);
    if (!a || !b)
      return std::nullopt;
    return norm(isa<arith::AddIOp>(def) ? *a + *b : *a - *b);
  }
  return std::nullopt;
}

static std::optional<int64_t> residueOf(OpFoldResult ofr, int64_t k) {
  if (auto c = getConstantIntValue(ofr))
    return ((*c % k) + k) % k;
  return residueOf(dyn_cast<Value>(ofr), k);
}

// The cut points a tensor axis of extent `n` takes for its digit boxes, as
// extents outermost first: every digit's inner and inner*radix.
static SmallVector<int64_t>
digitFactors(int64_t n, ArrayRef<triton::MaskState::Digit> ds) {
  SmallVector<int64_t> cuts;
  for (const auto &d : ds)
    for (int64_t c : {d.inner, d.inner * d.radix})
      if (c > 1 && c < n)
        cuts.push_back(c);
  llvm::sort(cuts, std::greater<int64_t>());
  cuts.erase(llvm::unique(cuts), cuts.end());
  SmallVector<int64_t> sizes;
  int64_t prev = n;
  for (int64_t c : cuts) {
    sizes.push_back(prev / c);
    prev = c;
  }
  sizes.push_back(prev);
  return sizes;
}

// THE POINTER OF A LOAD WHOSE MASK BOUNDS DIGITS, cut at them from the last
// axis (so axisRange still names earlier ones): each digit box bounds one state
// axis, the rest are whole; a wrap that never fires, or the box avoids, goes.
LogicalResult PtrAnalysis::cutAtMaskDigits(triton::LoadOp op,
                                            const triton::MaskState &mstate,
                                            Value &ptr,
                                            SmallVectorImpl<OpFoldResult> &dims,
                                            SmallVector<OpFoldResult> &lows,
                                            OpBuilder &builder) {
  auto it = knownPtrs.find(op.getPtr());
  auto tileType = dyn_cast<RankedTensorType>(op.getType());
  if (it == knownPtrs.end() || !tileType ||
      llvm::any_of(mstate.masks, [](Value m) { return bool(m); }))
    return failure();
  PtrState st = it->second;
  if (!st.isStructured() || st.isBlockPtr() || st.flatShape ||
      st.tensorRank() != tileType.getRank())
    return failure();
  auto digitsOf = [&](int32_t t) -> ArrayRef<triton::MaskState::Digit> {
    if (t < (int32_t)mstate.digits.size())
      return mstate.digits[t];
    return {};
  };
  auto dropIdleWrap = [&](PtrState::Axis &ax) {
    auto w = getConstantIntValue(ax.shape);
    auto s = getConstantIntValue(ax.stride);
    auto n = getConstantIntValue(ax.size);
    auto r = w && *w > 0 ? residueOf(ax.offset, *w) : std::nullopt;
    if (r && s && n && *s >= 0 && nonNegativeOFR(ax.offset) &&
        *r + (*n - 1) * *s < *w) {
      ax.offset = builder.getIndexAttr(*r);
      ax.shape = builder.getIndexAttr(0);
    }
  };
  for (int32_t t = st.tensorRank() - 1; t >= 0; t--) {
    if (digitsOf(t).empty())
      continue;
    auto [b, e] = st.axisRange(t);
    SmallVector<int64_t> have;
    for (auto d = b; d < e; d++) {
      auto n = getConstantIntValue(st.axes[d].size);
      if (!n || st.stepOf(d))
        return failure();
      dropIdleWrap(st.axes[d]);
      have.push_back(*n);
    }
    auto want = digitFactors(tileType.getShape()[t], digitsOf(t));
    auto common = commonRefinement(have, want);
    if (!common || refineTo(st, t, *common, builder).failed())
      return failure();
  }
  dims.clear();
  SmallVector<OpFoldResult> newLows;
  for (int32_t t = 0; t < st.tensorRank(); t++) {
    auto [b, e] = st.axisRange(t);
    auto ds = digitsOf(t);
    if (ds.empty()) {
      bool whole = getConstantIntValue(mstate.dims[t]) ==
                       std::optional<int64_t>(tileType.getShape()[t]) &&
                   hasConstZero(mstate.lowAt(t, builder));
      if (e - b != 1 && !whole)
        return failure();
      for (auto d = b; d + 1 < e; d++) {
        dims.push_back(st.axes[d].size);
        newLows.push_back(builder.getIndexAttr(0));
      }
      dims.push_back(e - b == 1 ? mstate.dims[t] : st.axes[e - 1].size);
      newLows.push_back(e - b == 1 ? mstate.lowAt(t, builder)
                                   : OpFoldResult(builder.getIndexAttr(0)));
      continue;
    }
    SmallVector<OpFoldResult> axisDims, axisLows;
    int64_t run = 1;
    for (auto d = e; d-- > b;) {
      int64_t n = *getConstantIntValue(st.axes[d].size);
      const triton::MaskState::Digit *box = nullptr;
      for (const auto &g : ds) {
        if (g.inner == run && g.inner * g.radix == run * n)
          box = &g;
        else if (g.inner < run * n && run < g.inner * g.radix)
          return failure();
      }
      int64_t lo = box ? box->lo : 0, dim = box ? box->hi - box->lo : n;
      auto &in = st.axes[d];
      if (box && !hasConstZero(in.shape)) {
        auto w = getConstantIntValue(in.shape);
        auto s = getConstantIntValue(in.stride);
        auto r = w ? residueOf(in.offset, *w) : std::nullopt;
        if (!w || !s || !r || *s <= 0 || *r + lo * *s < 0 ||
            *r + (lo + dim - 1) * *s >= *w)
          return failure();
        in.offset = builder.getIndexAttr(*r);
        in.shape = builder.getIndexAttr(0);
      }
      axisDims.push_back(builder.getIndexAttr(dim));
      axisLows.push_back(builder.getIndexAttr(lo));
      run *= n;
    }
    dims.append(axisDims.rbegin(), axisDims.rend());
    newLows.append(axisLows.rbegin(), axisLows.rend());
  }
  if (llvm::any_of(newLows, [](OpFoldResult l) { return !hasConstZero(l); }))
    lows = newLows;
  else
    lows.clear();
  ptr = st.createTTSMakeTensorPtrOp(builder, op.getLoc(), op.getPtr().getType());
  return success();
}

// A LOAD WHOSE BOX MASK IS EMPTY READS NOTHING (the caller's mask a box; a 0 of
// a gather's mask gives the axis up): its value is `other` everywhere, a splat
// in the load's own layout, and no DMA is left to time or to skip.
static Value splatIfEmpty(triton::LoadOp op, ArrayRef<OpFoldResult> dims,
                          Value scalarOther, OpBuilder &builder) {
  if (!scalarOther || llvm::none_of(dims, [](OpFoldResult d) {
        return getConstantIntValue(d) == std::optional<int64_t>(0);
      }))
    return nullptr;
  return triton::SplatOp::create(builder, op.getLoc(), op.getType(),
                                 scalarOther);
}

static std::optional<ArrayRef<int64_t>> tileShapeOf(Value ptr);

// A MASK THAT MaskAnalysis CANNOT PARSE IS STILL ONE BIT PER ELEMENT. When the
// address is structured (not a gather) the access keeps it and carries the
// whole mask as the element mask over a full-extent box, instead of giving up.
static bool canCarryUnparsedMask(Value ptr, Value mask, Type valueTy) {
  auto maskTy = dyn_cast<RankedTensorType>(mask.getType());
  auto valTy = dyn_cast<RankedTensorType>(valueTy);
  if (!maskTy || !valTy || maskTy.getShape() != valTy.getShape())
    return false;
  if (!tileShapeOf(ptr))
    return false;
  return !isa_and_nonnull<tts::MakeGatherScatterTensorPtrOp>(
      ptr.getDefiningOp());
}

static SmallVector<OpFoldResult> fullExtent(OpBuilder &b, Type ty) {
  SmallVector<OpFoldResult> d;
  for (int64_t n : cast<RankedTensorType>(ty).getShape())
    d.push_back(b.getIndexAttr(n));
  return d;
}


namespace {
struct HalfBox {
  SmallVector<OpFoldResult> dims, lows;
  OpFoldResult from, to;
  bool open;
};
} // namespace

// A prefix or suffix of a mixed-radix index is one box per digit over the window the other conjuncts leave:
// digits above j equal the bound's, digit j below (above) it, the rest free. Needs static windows under the
// top and c[k+1] == c[k] * extent[k]; else none.
static std::optional<SmallVector<HalfBox>>
boxesOfHalfSpace(const triton::MaskState &st, Location loc, OpBuilder &b) {
  const auto &h = *st.half;
  SmallVector<triton::MaskState::HalfSpace::Term> terms(h.terms.begin(),
                                                        h.terms.end());
  llvm::sort(terms, [](const auto &x, const auto &y) { return x.coef < y.coef; });
  const unsigned n = terms.size(), top = n - 1, rank = st.dims.size();
  if (terms[0].coef != 1)
    return std::nullopt;
  SmallVector<OpFoldResult> lo(rank), hi(rank);
  for (unsigned a = 0; a < rank; a++) {
    lo[a] = st.lowAt(a, b);
    hi[a] = addOFRs(lo[a], st.dims[a], loc, b);
  }
  SmallVector<int64_t> ext(n, 0);
  SmallVector<OpFoldResult> base(n);
  OpFoldResult uMin = b.getIndexAttr(0);
  for (unsigned k = 0; k < n; k++) {
    const auto &t = terms[k];
    if (t.axis >= rank || t.coef < 1 || t.inner < 1)
      return std::nullopt;
    for (unsigned q = 0; q < k; q++)
      if (terms[q].axis == t.axis)
        return std::nullopt;
    base[k] = floorDivOFR(lo[t.axis], t.inner, loc, b);
    uMin = addOFRs(uMin, mulOFRs(base[k], b.getIndexAttr(t.coef), loc, b), loc, b);
    if (k == top)
      continue;
    auto L = getConstantIntValue(lo[t.axis]), H = getConstantIntValue(hi[t.axis]);
    if (!L || !H || *L % t.inner || (*H - *L) % t.inner || *H <= *L)
      return std::nullopt;
    ext[k] = (*H - *L) / t.inner;
    if (terms[k + 1].coef != t.coef * ext[k])
      return std::nullopt;
  }
  OpFoldResult shift = addOFRs(uMin, h.offset, loc, b);
  OpFoldResult m = maxOFRs(subOFRs(h.bound, shift, loc, b), b.getIndexAttr(0), loc, b);
  SmallVector<OpFoldResult> digit(n);
  for (unsigned k = 0; k < n; k++) {
    OpFoldResult rest = k == top ? m : remOFRs(m, b.getIndexAttr(terms[k + 1].coef), loc, b);
    digit[k] = floorDivOFR(rest, terms[k].coef, loc, b);
  }
  auto zero = [&] { return OpFoldResult(b.getIndexAttr(0)); };
  auto mulC = [&](OpFoldResult x, int64_t c) { return mulOFRs(x, b.getIndexAttr(c), loc, b); };
  SmallVector<HalfBox> boxes;
  OpFoldResult above = zero();
  for (int j = (int)n - 1; j >= 0; j--) {
    HalfBox box;
    box.dims.assign(st.dims.begin(), st.dims.end());
    box.lows.resize(rank);
    for (unsigned a = 0; a < rank; a++)
      box.lows[a] = lo[a];
    for (unsigned k = 0; k < n; k++) {
      const auto &t = terms[k];
      OpFoldResult a0 = lo[t.axis], b0 = hi[t.axis];
      OpFoldResult at = mulC(addOFRs(base[k], digit[k], loc, b), t.inner);
      if ((int)k > j) {
        a0 = at;
        b0 = addOFRs(at, b.getIndexAttr(t.inner), loc, b);
      } else if ((int)k == j && !h.suffix) {
        b0 = at;
      } else if ((int)k == j) {
        a0 = j == 0 ? at : addOFRs(at, b.getIndexAttr(t.inner), loc, b);
      }
      OpFoldResult l = minOFRs(maxOFRs(a0, lo[t.axis], loc, b), hi[t.axis], loc, b);
      OpFoldResult u = maxOFRs(minOFRs(b0, hi[t.axis], loc, b), l, loc, b);
      box.dims[t.axis] = subOFRs(u, l, loc, b);
      box.lows[t.axis] = l;
    }
    const auto &t = terms[j];
    OpFoldResult s = addOFRs(above, shift, loc, b);
    box.open = false;
    if (!h.suffix) {
      box.from = s;
      box.to = addOFRs(s, mulC(digit[j], t.coef), loc, b);
    } else if (j > 0) {
      box.from = addOFRs(s, mulC(addOFRs(digit[j], b.getIndexAttr(1), loc, b), t.coef), loc, b);
      box.to = addOFRs(s, b.getIndexAttr(t.coef * ext[j]), loc, b);
      box.open = (unsigned)j == top;
    } else {
      box.from = addOFRs(s, digit[0], loc, b);
      box.to = addOFRs(s, b.getIndexAttr(ext[0]), loc, b);
    }
    above = addOFRs(above, mulC(digit[j], t.coef), loc, b);
    bool empty = false;
    for (auto d : box.dims)
      if (auto c = getConstantIntValue(d); c && *c == 0)
        empty = true;
    if (!empty)
      boxes.push_back(std::move(box));
  }
  if (boxes.empty())
    return std::nullopt;
  return boxes;
}

// Where the compared tensor lies in a box's interval: the select that puts the box's load in its elements.
static Value halfBoxMembership(OpBuilder &b, Location loc, Value lane,
                               const HalfBox &box) {
  auto ty = cast<RankedTensorType>(lane.getType());
  auto splat = [&](OpFoldResult o) -> Value {
    Value i = ofrToIndexValue(o, loc, b);
    i = arith::IndexCastOp::create(b, loc, ty.getElementType(), i);
    return triton::SplatOp::create(b, loc, ty, i);
  };
  Value m = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, lane,
                                  splat(box.from));
  if (!box.open)
    m = arith::AndIOp::create(
        b, loc, m,
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, lane,
                              splat(box.to)));
  return m;
}

static bool spreadBoxOnTile(const HalfBox &box, ArrayRef<int64_t> tile, Type valueTy,
                            SmallVector<OpFoldResult> &dims, SmallVector<OpFoldResult> &lows,
                            OpBuilder &b, Location loc) {
  dims = box.dims;
  lows = box.lows;
  bool noLows = llvm::all_of(lows, [](OpFoldResult l) {
    auto c = getConstantIntValue(l);
    return c && *c == 0;
  });
  if (noLows)
    lows.clear();
  auto have = dyn_cast<RankedTensorType>(valueTy);
  if (!have || have.getRank() == (int64_t)tile.size())
    return true;
  auto re = reassociationBetween(tile, have.getShape());
  if (!re)
    return false;
  auto d = spreadOverSplit(dims, tile, *re, true, b, loc);
  std::optional<SmallVector<OpFoldResult>> l =
      lows.empty() ? std::optional(SmallVector<OpFoldResult>{})
                   : spreadOverSplit(lows, tile, *re, false, b, loc);
  if (!d || !l)
    return false;
  dims = *d;
  lows = *l;
  return true;
}

// A half-space mask is one access per box; the loads merge by the compared tensor's value, the stores need no
// merge. Nothing is built unless every box takes the tile's split.
static LogicalResult rewriteHalfSpaceLoad(triton::LoadOp op, Value ptr,
                                          const triton::MaskState &st,
                                          Value scalarOther, OpBuilder &builder) {
  Location loc = op.getLoc();
  auto tile = tileShapeOf(ptr);
  auto boxes = boxesOfHalfSpace(st, loc, builder);
  if (!tile || !boxes || isa_and_nonnull<tts::MakeGatherScatterTensorPtrOp>(ptr.getDefiningOp()))
    return failure();
  SmallVector<std::pair<SmallVector<OpFoldResult>, SmallVector<OpFoldResult>>> spread;
  for (auto &box : *boxes) {
    SmallVector<OpFoldResult> d, l;
    if (!spreadBoxOnTile(box, *tile, op.getType(), d, l, builder, loc))
      return failure();
    spread.push_back({d, l});
  }
  Attribute encoding = triton::encodingReplacing(op.getType(), *tile);
  auto want = cast<RankedTensorType>(op.getType());
  Value acc;
  for (int i = (int)boxes->size() - 1; i >= 0; i--) {
    auto load = tts::LoadOp::create(builder, loc, ptr, spread[i].first,
                                    spread[i].second, scalarOther, Value(), encoding);
    Value r = load.getResult();
    auto got = cast<RankedTensorType>(r.getType());
    if (got.getRank() != want.getRank()) {
      auto re = reassociationBetween(got.getShape(), want.getShape());
      if (!re)
        return failure();
      r = tensor::CollapseShapeOp::create(builder, loc, want, r, *re);
    }
    if (acc) {
      Value in = halfBoxMembership(builder, loc, st.half->lane, (*boxes)[i]);
      if (auto inTy = cast<RankedTensorType>(in.getType()); inTy.getEncoding() != want.getEncoding())
        in = triton::gpu::ConvertLayoutOp::create(builder, loc, inTy.cloneWithEncoding(want.getEncoding()), in);
      if (auto inTy = cast<RankedTensorType>(in.getType()); inTy.getShape() != want.getShape())
        in = triton::BroadcastOp::create(builder, loc, inTy.clone(want.getShape()), in);
      r = arith::SelectOp::create(builder, loc, in, r, acc);
    }
    acc = r;
  }
  op.replaceAllUsesWith(acc);
  op->erase();
  return success();
}

static LogicalResult rewriteHalfSpaceStore(triton::StoreOp op, Value ptr, Value val,
                                           const triton::MaskState &st, OpBuilder &builder) {
  Location loc = op.getLoc();
  auto tile = tileShapeOf(ptr);
  auto boxes = boxesOfHalfSpace(st, loc, builder);
  if (!tile || !boxes || isa_and_nonnull<tts::MakeGatherScatterTensorPtrOp>(ptr.getDefiningOp()))
    return failure();
  SmallVector<std::pair<SmallVector<OpFoldResult>, SmallVector<OpFoldResult>>> spread;
  for (auto &box : *boxes) {
    SmallVector<OpFoldResult> d, l;
    if (!spreadBoxOnTile(box, *tile, val.getType(), d, l, builder, loc))
      return failure();
    spread.push_back({d, l});
  }
  auto have = dyn_cast<RankedTensorType>(val.getType());
  if (have && have.getRank() != (int64_t)tile->size()) {
    auto re = reassociationBetween(*tile, have.getShape());
    if (!re)
      return failure();
    val = expandOntoTile(builder, loc, val, *tile, *re);
  }
  for (auto &[d, l] : spread)
    tts::StoreOp::create(builder, loc, ptr, val, d, l, Value());
  op->erase();
  return success();
}

// The conjuncts of an i1 `and` tree, in order.
static void conjunctsOf(Value mask, SmallVectorImpl<Value> &out) {
  if (auto a = mask.getDefiningOp<arith::AndIOp>()) {
    conjunctsOf(a.getLhs(), out);
    conjunctsOf(a.getRhs(), out);
    return;
  }
  out.push_back(mask);
}

// A mask that is no box as a whole may hold a conjunct that is one: the conjunct whose box says the most
// (digits, then a bound), for the access's box; the caller keeps the whole mask as the element mask.
static Value findBoxConjunct(Value mask, bool useUnsafeMask, Location loc, OpBuilder &b,
                             ArrayRef<int64_t> shape, bool digits = true) {
  SmallVector<Value> conjuncts;
  conjunctsOf(mask, conjuncts);
  if (conjuncts.size() < 2 || conjuncts.size() > 4)
    return Value();
  int best = 0;
  Value out;
  for (Value c : conjuncts) {
    triton::MaskState one(useUnsafeMask, true);
    if (one.parse(c, loc, b).failed() || one.half || !one.isMask() ||
        !one.getUnstructuredMasks().empty() || one.dims.size() != shape.size() ||
        (one.hasDigits() && !digits))
      continue;
    bool bounded = one.hasLows();
    for (auto [i, d] : llvm::enumerate(one.dims))
      bounded |= getConstantIntValue(d) != std::optional<int64_t>(shape[i]);
    int score = one.hasDigits() ? 2 : bounded ? 1 : 0;
    if (score > best) {
      best = score;
      out = c;
    }
  }
  return out;
}

// THE ADDRESS ALONE DECIDES STRUCTURED; whenever the box reading of the mask
// is refused for a structured pointer, the access retries with the whole mask
// as its element mask over the full extent (wholeMask).
LogicalResult PtrAnalysis::rewriteLoadOp(triton::LoadOp op,
                                         bool useUnsafeMask, bool wholeMask) {
  auto ptr = ptrMap.lookupOrNull(op.getPtr());
  auto mask = op.getMask();
  auto other = op.getOther();
  auto loc = op.getLoc();

  if (!ptr) {
    return refuse(op, "pointer is not replace with tts.make_tptr so loadOp "
                      "cannot be rewritten");
  }

  auto ptrType = dyn_cast<triton::PointerType>(ptr.getType());
  if (ptrType && !isa<ShapedType>(ptrType.getPointeeType())) {
    return refuse(op, "scalar loadOp will not be rewritten");
  }

  ArrayRef<OpFoldResult> dims;
  SmallVector<OpFoldResult> spreadStorage;
  SmallVector<OpFoldResult> lows;
  mlir::triton::MaskState mstate(useUnsafeMask, true);
  Value scalarOther;
  Value elemMask;
  bool boxMask = false;

  OpBuilder builder(op);
  // Analyze the mask operand to determine at runtime the size of the data we
  // are moving.
  if (mask) {
    bool carry = canCarryUnparsedMask(ptr, mask, op.getType());
    bool parsed = !wholeMask && mstate.parseMask(mask, loc, builder).succeeded();
    bool partial = false;
    if (!parsed && !wholeMask && carry) {
      auto valueTy = dyn_cast<RankedTensorType>(op.getType());
      Value box = valueTy ? findBoxConjunct(mask, useUnsafeMask, loc, builder, valueTy.getShape()) : Value();
      mstate.~MaskState();
      new (&mstate) mlir::triton::MaskState(useUnsafeMask, true);
      if (box && mstate.parse(box, loc, builder).succeeded()) {
        parsed = partial = true;
        elemMask = mask;
      } else {
        mstate.~MaskState();
        new (&mstate) mlir::triton::MaskState(useUnsafeMask, true);
      }
    }
    if (!parsed && !carry)
      return refuse(op, "MaskAnalysis failed");
    if (!parsed) {
      mstate.dims.assign(fullExtent(builder, op.getType()));
      mstate.masks.assign(mstate.dims.size(), nullptr);
      mstate.digits.clear();
      mstate.lows.clear();
      elemMask = mask;
    }
    if (parsed && mstate.half) {
      Value so = other ? utils::getScalarValue(other, loc, builder) : Value();
      if ((other && !so) || !mstate.getUnstructuredMasks().empty() ||
          mstate.hasDigits() ||
          failed(rewriteHalfSpaceLoad(op, ptr, mstate, so, builder))) {
        if (carry && !wholeMask)
          return rewriteLoadOp(op, useUnsafeMask, true);
        return refuse(op, "a half-space mask that does not split into boxes");
      }
      return success();
    }
    // WHICH AXIS THE MASK IS ON PICKS THE CARRIER, not which direction the
    // access goes. A mask on the gathered axis says WHICH ROWS PARTICIPATE,
    // which is what a partial gather IS -- an address fact, and the pointer
    // describes addresses. Anything else is per element and rides on the
    // access. Realising either -- a select, a clamp, a park -- stays the
    // consumer's call.
    if (parsed)
      foldScalarPredicate(mstate, loc, builder);
    auto unstructured = mstate.getUnstructuredMasks();
    boxMask = unstructured.empty() && parsed && !partial;
    if (!unstructured.empty()) {
      if (unstructured.size() > 1) {
        if (carry && !wholeMask)
          return rewriteLoadOp(op, useUnsafeMask, true);
        return refuse(
            op, "MaskAnalysis failed for more than one unstructured masks");
      }
      // The axis the mask owns is read WHOLE: the consumer is what narrows it,
      // and the `0` that marks a given-up axis would read nothing.
      auto tileType = dyn_cast<RankedTensorType>(op.getType());
      if (!tileType) {
        return failure();
      }
      unsigned dim = unstructured.front().first;
      if (Value gathered = rebuildGatherWithMask(op, ptr, mstate, loc, builder)) {
        ptr = gathered;
      } else {
        elemMask = mask;
        mstate.dims[dim] = builder.getIndexAttr(tileType.getShape()[dim]);
        if (mstate.hasLows())
          mstate.lows[dim] = builder.getIndexAttr(0);
      }
    }
    dims = mstate.dims;
    lows = maskLows(mstate);

    if (mstate.hasDigits()) {
      if (failed(cutAtMaskDigits(op, mstate, ptr, spreadStorage, lows,
                                  builder))) {
        if (carry && !wholeMask)
          return rewriteLoadOp(op, useUnsafeMask, true);
        return refuse(op, "a mask on digits of a pointer that cannot be cut "
                          "at them");
      }
      dims = spreadStorage;
      auto tile = tileShapeOf(ptr);
      auto want = dyn_cast<RankedTensorType>(op.getType());
      if (elemMask && tile && want && tile->size() != (size_t)want.getRank()) {
        auto re = reassociationBetween(*tile, want.getShape());
        if (!re)
          return rewriteLoadOp(op, useUnsafeMask, true);
        elemMask = expandOntoTile(builder, loc, elemMask, *tile, *re);
      }
    }

    // THE TILE MAY OUTRANK THE VALUE once an axis is split, and the mask is
    // still one bound per tensor axis. Spread it over the cut, or refuse.
    if (auto tile = tileShapeOf(ptr); tile && !mstate.hasDigits()) {
      auto want = dyn_cast<RankedTensorType>(op.getType());
      if (want && tile->size() != want.getRank()) {
        auto re = reassociationBetween(*tile, want.getShape());
        auto spreadDims = re ? spreadOverSplit(dims, *tile, *re, true, builder, loc)
                             : std::nullopt;
        // An absent lower bound stays absent -- maskLows returns an
        // empty vector for that, and spreading it would refuse a mask that has
        // nothing to spread.
        std::optional<SmallVector<OpFoldResult>> spreadLows;
        if (lows.empty())
          spreadLows = SmallVector<OpFoldResult>{};
        else if (re)
          spreadLows = spreadOverSplit(lows, *tile, *re, false, builder, loc);
        if (!spreadDims || !spreadLows) {
          if (carry && !wholeMask)
            return rewriteLoadOp(op, useUnsafeMask, true);
          return refuse(op, "the mask does not survive the axis split");
        }
        spreadStorage = *spreadDims;
        dims = spreadStorage;
        lows = *spreadLows;
        if (elemMask)
          elemMask = expandOntoTile(builder, loc, elemMask, *tile, *re);
      }
    }
  }

  if (other) {
    assert(mask && "other value used while no masks are specified");

    scalarOther = utils::getScalarValue(other, loc, builder);
    if (!scalarOther) {
      return refuse(op, "other value used in masked load produced by "
                        "unsupported instruction");
    }
  }
  if (Value empty = boxMask ? splatIfEmpty(op, dims, scalarOther, builder)
                            : Value()) {
    op.replaceAllUsesWith(empty);
    op->erase();
    return success();
  }

  // The structured load keeps the layout of the load it replaces -- an encoding is
  // a fact about the value, not about how its address was spelled -- reshaped
  // onto the tile when a split made the two differ.
  Attribute encoding;
  if (auto tile = tileShapeOf(ptr))
    encoding = triton::encodingReplacing(op.getType(), *tile);
  auto loadOp = tts::LoadOp::create(builder, loc, ptr, dims, lows, scalarOther,
                                    elemMask, encoding);

  LLVM_DEBUG({
    llvm::dbgs() << "creating tts::load:\n";
    loadOp->dump();
  });

  Value result = loadOp.getResult();
  auto want = dyn_cast<RankedTensorType>(op.getType());
  auto got = dyn_cast<RankedTensorType>(result.getType());
  if (want && got && want.getRank() != got.getRank()) {
    auto re = reassociationBetween(got.getShape(), want.getShape());
    if (!re) {
      return refuse(op, "the split tile does not fold back to the value");
    }
    result = tensor::CollapseShapeOp::create(builder, loc, want, result, *re);
  }
  op.replaceAllUsesWith(result);
  op->erase();
  return success();
}

// Structured values from the TritonStructuredDialect have offsets and strides
// that might change in each loop iteration and hence will appear in an scf.for
// iter-args like so:
//
// %structured, %offsets, %strides  = tts.get_structured_state
// scf.for (%arg0 = %structured, %arg1 = %offsets, %arg2 = %strides) {
//   %a = %arg0 + 1
//   %b = %b + 2
//   scf.for (%arg1 = %b) {
//      ...
//   }
// }
//
// In `rewriteForOp`, we have to recognize such structured values in order to
// rewrite their PtrState accordingly. Previously, only values of Pointer-like
// type (e.g.: tensor<tt.ptr<>> or tt.ptr<tensor<>>), so detecting these values
// is as easy as checking the type.
//
// Now, tensor of indices could also appear in a loop's iter-arg. To reliably
// detect all such cases, we perform a BFS-like traversal of the IR where the
// sources are the results of `tts.get_structured_state`. All values that
// originate from the results of `tts.get_structured_state` are consider
// "maybeStructured". If a loop's iter-arg is considered "maybeStructured", we
// must set up their PtrState during `rewriteForOp`.
void PtrAnalysis::initializeMaybeStructuredArgs(Operation *op) {
  std::queue<Value> q;
  DenseSet<Value> visited;

  op->walk([&q, &visited](tts::GetStructuredStateOp getStateOp) {
    Value value = getStateOp->getResult(0);
    visited.insert(value);
    q.push(value);
  });

  while (!q.empty()) {
    auto v = q.front();
    q.pop();
    for (auto user : v.getUsers()) {
      // scf.for is a special case. We have 2 set of values to consider:
      // - iter-args
      // - loop results
      // for every init arg that originates from a `tts.get_structured_state`
      // op, its corresponding iter-arg and loop result will also be considered
      // "maybeStructured".
      if (auto forOp = dyn_cast<scf::ForOp>(user)) {
        for (auto [argIndex, arg] :
             llvm::zip(llvm::index_range(0, forOp.getInitArgs().size()),
                       forOp.getInitArgs())) {
          if (arg != v) {
            continue;
          }
          auto iterArg = forOp.getRegionIterArg(argIndex);
          auto tiedLoopRes = forOp.getTiedLoopResult(iterArg);
          SmallVector<Value> neighbors{iterArg, tiedLoopRes};
          for (auto neighbor : neighbors) {
            maybeStructuredArgs.insert(neighbor);
            if (!visited.contains(neighbor)) {
              visited.insert(neighbor);
              q.push(neighbor);
            }
          }
        }
      } else {
        for (auto res : user->getResults()) {
          if (res.getType() != v.getType()) {
            continue;
          }
          maybeStructuredArgs.insert(res);
          if (!visited.contains(res)) {
            visited.insert(res);
            q.push(res);
          }
        }
      }
    }
  }
}

LogicalResult PtrAnalysis::rewriteStoreOp(triton::StoreOp op,
                                          bool useUnsafeMask, bool wholeMask) {
  auto ptr = ptrMap.lookupOrNull(op.getPtr());
  auto val = op.getValue();
  auto mask = op.getMask();
  auto loc = op.getLoc();

  if (!ptr) {
    return refuse(op, "pointer is not replace with tts.make_tptr so storeOp "
                      "cannot be rewritten");
  }

  auto ptrType = dyn_cast<triton::PointerType>(ptr.getType());
  if (ptrType && !isa<ShapedType>(ptrType.getPointeeType())) {
    return refuse(op, "scalar storeOp will not be rewritten");
  }

  ArrayRef<OpFoldResult> dims;
  SmallVector<OpFoldResult> spreadStorage;
  SmallVector<OpFoldResult> lows;
  Value elemMask;
  mlir::triton::MaskState mstate(useUnsafeMask, true);

  OpBuilder builder(op);

  // Analyze the mask operand to determine at runtime the size of the data
  // are moving.
  if (mask) {
    bool carry = canCarryUnparsedMask(ptr, mask, val.getType());
    bool parsed = !wholeMask && mstate.parseMask(mask, loc, builder).succeeded();
    if (!parsed && !wholeMask && carry) {
      auto valueTy = dyn_cast<RankedTensorType>(val.getType());
      Value box = valueTy ? findBoxConjunct(mask, useUnsafeMask, loc, builder, valueTy.getShape(), false)
                          : Value();
      mstate.~MaskState();
      new (&mstate) mlir::triton::MaskState(useUnsafeMask, true);
      if (box && mstate.parse(box, loc, builder).succeeded()) {
        parsed = true;
        elemMask = mask;
      } else {
        mstate.~MaskState();
        new (&mstate) mlir::triton::MaskState(useUnsafeMask, true);
      }
    }
    if (!parsed && !carry)
      return refuse(op, "MaskAnalysis failed");
    if (!parsed) {
      mstate.dims.assign(fullExtent(builder, val.getType()));
      mstate.masks.assign(mstate.dims.size(), nullptr);
      mstate.digits.clear();
      mstate.lows.clear();
      elemMask = mask;
    }
    if (mstate.hasDigits()) {
      if (carry && !wholeMask)
        return rewriteStoreOp(op, useUnsafeMask, true);
      return refuse(op, "a mask on digits on a store");
    }
    if (parsed && mstate.half) {
      if (!mstate.getUnstructuredMasks().empty() || mstate.hasDigits() ||
          failed(rewriteHalfSpaceStore(op, ptr, val, mstate, builder))) {
        if (carry && !wholeMask)
          return rewriteStoreOp(op, useUnsafeMask, true);
        return refuse(op, "a half-space mask that does not split into boxes");
      }
      return success();
    }
    // THE SAME RULE AS THE LOAD, which is the point: the axis picks the carrier
    // and the direction does not. A mask on the gathered axis is the partial
    // gather itself and goes on the pointer; anything else is per element and
    // goes in tts.store's own slot, where nothing about the pointer is lost.
    if (parsed)
      foldScalarPredicate(mstate, loc, builder);
    if (parsed && !mstate.getUnstructuredMasks().empty()) {
      // THE WHOLE MASK, not the axis fragment MaskState kept: elem_mask is one
      // bit per ELEMENT, and triton already broadcast the operand to the tile.
      // The box dims stay as they are -- a clamp and a mask that agree are the
      // same answer, and the clamp is what sizes the transfer.
      auto [dim, m] = mstate.getUnstructuredMasks()[0];
      (void)m;
      if (Value gathered = rebuildGatherWithMask(op, ptr, mstate, loc, builder)) {
        ptr = gathered;
      } else {
        elemMask = mask;
        mstate.dims[dim] = builder.getIndexAttr(
            cast<ShapedType>(val.getType()).getShape()[dim]);
        mstate.masks[dim] = nullptr;
        if (mstate.hasLows())
          mstate.lows[dim] = builder.getIndexAttr(0);
      }
    }
    dims = mstate.dims;
    lows = maskLows(mstate);
    // THE SAME SPREAD AS THE LOAD: one bound per tensor axis has to become one
    // per state axis once a split parts the two.
    if (auto tile = tileShapeOf(ptr)) {
      auto have = dyn_cast<RankedTensorType>(val.getType());
      if (have && have.getRank() != (int64_t)tile->size()) {
        auto re = reassociationBetween(*tile, have.getShape());
        auto spreadDims = re ? spreadOverSplit(dims, *tile, *re, true, builder, loc)
                             : std::nullopt;
        std::optional<SmallVector<OpFoldResult>> spreadLows;
        if (lows.empty())
          spreadLows = SmallVector<OpFoldResult>{};
        else if (re)
          spreadLows = spreadOverSplit(lows, *tile, *re, false, builder, loc);
        if (!spreadDims || !spreadLows) {
          if (carry && !wholeMask)
            return rewriteStoreOp(op, useUnsafeMask, true);
          return refuse(op, "the mask does not survive the axis split");
        }
        spreadStorage = *spreadDims;
        dims = spreadStorage;
        lows = *spreadLows;
        if (elemMask)
          elemMask = expandOntoTile(builder, loc, elemMask, *tile, *re);
      }
    }
  }

  // THE MIRROR OF THE LOAD'S FOLD: the pointer may walk more axes than the
  // value has, so the value is expanded to meet it.
  if (auto tile = tileShapeOf(ptr)) {
    auto have = dyn_cast<RankedTensorType>(val.getType());
    if (have && have.getRank() != (int64_t)tile->size()) {
      auto re = reassociationBetween(*tile, have.getShape());
      if (!re) {
        return refuse(op, "the value does not fold onto the split tile");
      }
      val = expandOntoTile(builder, loc, val, *tile, *re);
    }
  }

  auto storeOp =
      tts::StoreOp::create(builder, loc, ptr, val, dims, lows, elemMask);

  LLVM_DEBUG({
    llvm::dbgs() << "creating tts::store:\n";
    storeOp->dump();
  });

  op->erase();
  return success();
}

static std::optional<ArrayRef<int64_t>> tileShapeOf(Value ptr);

// THE ONLY COMPLETE OBSERVATION POINT. 107 places return a bare failure and
// none of them knows it ended an access; this one does. Loads and stores only --
// a failed addptr takes its load with it, so counting both counts one twice.
// WHICH RUNG THE ACCESS ACTUALLY LANDED ON, read off the pointer it was given.
// Captured before the rewrite because that erases the access.
void PtrAnalysis::recordRung(Value ptr, Value tptr) {
  if (!tileShapeOf(ptr))
    return;
  if (tptr && isa_and_nonnull<tts::MakeGatherScatterTensorPtrOp>(
                  tptr.getDefiningOp()))
    demotionCounts.rung2++;
  else
    demotionCounts.rung1++;
}

void PtrAnalysis::recordNotRewritten(Value ptr) {
  if (!tileShapeOf(ptr)) {
    demotionCounts.neverRewrittenScalar++;
    return;
  }
  auto it = refusalOfPtr.find(ptr);
  const char *why = it != refusalOfPtr.end() ? it->second : lastRefusal;
  demotionCounts.neverRewritten++;
  demotionCounts.neverRewrittenReasons[why ? why : "not named here"]++;
}

// POST-CONDITION: a mask never degrades a structured access. A load/store that
// had a structured pointer and a mask but was left unrewritten is a compile error.
static bool maskDegradedStructured(Operation *op, Value tptr, Value mask) {
  if (!mask || !tptr || !tileShapeOf(tptr))
    return false;
  if (isa_and_nonnull<tts::MakeGatherScatterTensorPtrOp>(tptr.getDefiningOp()))
    return false;
  op->emitError("a mask degraded a structured access: the address is a box "
                "and the mask must ride as an element mask");
  return true;
}

LogicalResult PtrAnalysis::rewriteOp(Operation *rootOp, bool useUnsafeMask) {
  useUnsafeMaskForRun = useUnsafeMask;
  bool degraded = false;
  LLVM_DEBUG({
    llvm::dbgs() << "rewriting rootOp\n";
    rootOp->dump();
  });

  rootOp->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op == rootOp) {
      return WalkResult::advance();
    }
    return TypeSwitch<Operation *, WalkResult>(op)
        .Case<triton::AddPtrOp>([&](auto addptr) {
          lastRefusal = nullptr;
          if (rewriteAddptrOp(addptr).failed()) {
            LLVM_DEBUG(
                addptr->emitRemark("PtrAnalysis: Failed to rewrite AddPtrOp"));
            // Parked, not counted: the ACCESS is what gets counted, below.
            if (lastRefusal)
              refusalOfPtr[addptr.getResult()] = lastRefusal;
          }
          return WalkResult::advance();
        })
        .Case<triton::gpu::ConvertLayoutOp>([&](auto cvt) {
          if (rewriteConvertLayoutOp(cvt).failed()) {
            LLVM_DEBUG(cvt->emitRemark(
                "PtrAnalysis: Failed to rewrite ConvertLayoutOp"));
          }
          return WalkResult::advance();
        })
        .Case<triton::LoadOp>([&](auto load) {
          lastRefusal = nullptr;
          Value ptr = load.getPtr(), tptr = ptrMap.lookupOrNull(ptr);
          if (rewriteLoadOp(load, useUnsafeMask).failed()) {
            LLVM_DEBUG(
                load->emitRemark("PtrAnalysis: Failed to rewrite LoadOp"));
            recordNotRewritten(ptr);
            degraded |= maskDegradedStructured(load, tptr, load.getMask());
            return WalkResult::advance();
          }
          recordRung(ptr, tptr);
          return WalkResult::skip();
        })
        .Case<triton::StoreOp>([&](auto store) {
          lastRefusal = nullptr;
          Value ptr = store.getPtr(), tptr = ptrMap.lookupOrNull(ptr);
          if (rewriteStoreOp(store, useUnsafeMask).failed()) {
            LLVM_DEBUG(
                store->emitRemark("PtrAnalysis: Failed to rewrite StoreOp"));
            recordNotRewritten(ptr);
            degraded |= maskDegradedStructured(store, tptr, store.getMask());
            return WalkResult::advance();
          }
          recordRung(ptr, tptr);
          return WalkResult::skip();
        })
        .Case<scf::ForOp>([&](auto forOp) {
          // `rewriteForOp` recursively visits its children, so regardless
          // whether the rewrite succeeds or not, we need to return "skip" so
          // that the the walk does not visit the for-op's child operations
          // the second time.
          if (rewriteForOp(forOp).failed()) {
            LLVM_DEBUG(
                forOp->emitRemark("PtrAnalysis: Failed to rewrite ForOp"));
          }
          return WalkResult::skip();
        })
        .Case<tts::GetStructuredStateOp>(
            [&](tts::GetStructuredStateOp getStateOp) {
              // For tensor of indices potentially being used in pointer
              // arithmetic sequence, we need to manually populate the state of
              // none already exists.
              // This process is necessary because unlike triton pointers in a
              // loop which always have a `tt.addptr` that triggers the rewrite
              // process which includes generating the ops for updating offsets
              // and strides, tensor of indices only have a simple `arith.addi`
              // (or other arith ops).
              // Without visiting these ops manually, the ops to update the
              // offsets and strides would not be generated.
              auto tritonValue = getStateOp->getOperand(0);
              if (!knownPtrs.contains(tritonValue)) {
                PtrState state;
                OpBuilder b(getStateOp);
                if (succeeded(visitOperand(tritonValue, state,
                                           getStateOp->getLoc(), b)) &&
                    state.isStructured()) {
                  knownPtrs[tritonValue] = state;
                } else {
                  LLVM_DEBUG(getStateOp->emitRemark(
                      "PtrAnalysis: Failed to populate ptr "
                      "state for tensor of indices"));
                }
              }

              return WalkResult::skip();
            })
        .Default([&](Operation *other) {
          // NO LIST OF OP NAMES HERE. Which ops are stride-0 pointer ops is a
          // question visitOperand already answers; naming them a second time
          // is a copy that drifts (philosophy 13, rule 5).
          //
          // WHAT BOUNDS OFFERING IT TO EVERYTHING is visitOperand itself, not a
          // measurement: rewriteStride0PtrOp declines a result that is not a
          // ranked tensor of pointers, then declines whatever visitOperand
          // cannot read. Its tensor arm is a closed else-if chain, and the only
          // pointer-tensor producers in it are the four that used to be listed
          // plus tt.addptr, which has its own Case. tt.int_to_ptr and tt.cat
          // reach this Default and are refused there -- their visitOperand arms
          // are in the SCALAR pointer branch, which a tensor never enters.
          if (other->getNumResults() >= 1) {
            (void)rewriteStride0PtrOp(other);
          }
          return WalkResult::advance();
        });
  });

  return degraded ? failure() : success();
}

} // namespace tts
} // namespace mlir
