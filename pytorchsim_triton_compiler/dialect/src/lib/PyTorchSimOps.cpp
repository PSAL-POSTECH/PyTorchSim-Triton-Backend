#include "PyTorchSim/PyTorchSimOps.h"
#include "PyTorchSim/PyTorchSimDialect.h"
#include "PyTorchSim/PyTorchSimTransfer.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

using namespace mlir;
using namespace pytorchsim;

#define GET_OP_CLASSES
#include "PyTorchSim/PyTorchSimOps.cpp.inc"

LogicalResult TransferOp::verify() { return verifyTransfer(*this); }

LogicalResult WaitOp::verify() { return verifyWait(*this); }

MutableOperandRange TransferOp::getDpsInitsMutable() { return transferDpsInits(*this); }

void TransferOp::getEffects(EffectList &effects) { transferEffects(*this, effects); }

LogicalResult DotOp::verify() {
  auto a = cast<ShapedType>(getA().getType());
  auto b = cast<ShapedType>(getB().getType());
  auto c = cast<ShapedType>(getInit().getType());
  int64_t r = c.getRank();
  if (r < 2 || a.getRank() != r || b.getRank() != r)
    return emitOpError("a, b and init share one rank of two or more");
  if (auto maps = getIndexingMaps()) {
    if (maps->size() != 3)
      return emitOpError("states a map for each of a, b and init");
    return success();
  }
  if (a.getDimSize(r - 1) != b.getDimSize(r - 2) || a.getDimSize(r - 2) != c.getDimSize(r - 2) ||
      b.getDimSize(r - 1) != c.getDimSize(r - 1))
    return emitOpError("a is [..,M,K], b [..,K,N] and init [..,M,N]");
  if (getNumResults() == 1 && getResult().getType() != getInit().getType())
    return emitOpError("the product it yields is not the init's type");
  return success();
}

/// Occupies the systolic array in every form; on buffers reads `a` and `b` and adds into `init`.
void DotOp::getEffects(EffectList &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), UnitState::get());
  addOnBuffer(effects, MemoryEffects::Read::get(), getAMutable());
  addOnBuffer(effects, MemoryEffects::Read::get(), getBMutable());
  addOnBuffer(effects, MemoryEffects::Read::get(), getInitMutable());
  addOnBuffer(effects, MemoryEffects::Write::get(), getInitMutable());
}

/// Occupies the unit that carries it in every form; on buffers reads `src` and writes part of
/// `dst`, which it also reads since a window or broadcast leaves the rest of `dst` as it was.
void ConvertLayoutOp::getEffects(EffectList &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), UnitState::get());
  addOnBuffer(effects, MemoryEffects::Read::get(), getSrcMutable());
  addOnBuffer(effects, MemoryEffects::Read::get(), getDstMutable());
  addOnBuffer(effects, MemoryEffects::Write::get(), getDstMutable());
}

/// Occupies the unit that carries it in every form; on buffers reads `src` and `index` and writes
/// all of `init`.
void GatherOp::getEffects(EffectList &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), UnitState::get());
  addOnBuffer(effects, MemoryEffects::Read::get(), getSrcMutable());
  addOnBuffer(effects, MemoryEffects::Read::get(), getIndexMutable());
  addOnBuffer(effects, MemoryEffects::Write::get(), getInitMutable());
}

/// The combiner's block takes two elements of `src`'s type and yields one.
LogicalResult DistributedReductionOp::verify() {
  Type elem = cast<BaseMemRefType>(getSrc().getType()).getElementType();
  Block &block = getCombiner().front();
  if (block.getNumArguments() != 2 || block.getArgument(0).getType() != elem ||
      block.getArgument(1).getType() != elem)
    return emitOpError("the combiner takes two elements of the source's type");
  auto yield = dyn_cast<YieldOp>(block.getTerminator());
  if (!yield || yield.getValues().size() != 1 || yield.getValues()[0].getType() != elem)
    return emitOpError("the combiner ends in a pytorchsim.yield of one element of the source's type");
  return success();
}

/// An id and a rank that are not negative; the shared start of every record's check.
static LogicalResult checkRecord(Operation *op, int64_t id, int64_t rank) {
  if (id < 0 || rank < 0)
    return op->emitOpError("id and rank are not negative");
  return success();
}

/// A capacity of one positive entry per dim.
static LogicalResult checkCapacity(Operation *op, DenseI64ArrayAttr cap, int64_t rank) {
  if (!cap || (int64_t)cap.size() != rank || llvm::any_of(cap.asArrayRef(), [](int64_t c) { return c < 1; }))
    return op->emitOpError("an array record states a positive capacity per dim");
  return success();
}

/// A scalar record is of rank 0.
LogicalResult RuntimeAttributeScalarOp::verify() {
  if (failed(checkRecord(*this, getId(), getRank())))
    return failure();
  if (getRank() != 0)
    return emitOpError("a scalar record is of rank 0");
  return success();
}

/// One extent and one stride per dim, and a positive capacity per dim.
LogicalResult RuntimeAttributeArrayOp::verify() {
  int64_t rank = getRank();
  if (failed(checkRecord(*this, getId(), rank)))
    return failure();
  if ((int64_t)getExtents().size() != rank || (int64_t)getStrides().size() != rank)
    return emitOpError("an array record reads `source` from `base` at one extent and stride per dim");
  return checkCapacity(*this, getCapacityAttr(), rank);
}

/// One index per dim of the record it reads.
LogicalResult RuntimeAttributeElementOp::verify() {
  if (failed(checkRecord(*this, getId(), getRank())))
    return failure();
  if ((int64_t)getIndices().size() != getRank())
    return emitOpError("an element yields its value at one index per dim of its record");
  return success();
}

/// One trip index per leading extent, at most one per dim, and a positive capacity per dim.
LogicalResult RuntimeAttributeIndexOp::verify() {
  int64_t rank = getRank();
  if (failed(checkRecord(*this, getId(), rank)))
    return failure();
  if ((int64_t)getExtents().size() > rank)
    return emitOpError("an index record snapshots `source` at one trip index per leading extent");
  return checkCapacity(*this, getCapacityAttr(), rank);
}

/// The result's elements hold every lane's number, lanes - 1 the largest, unsigned.
LogicalResult LaneIdOp::verify() {
  unsigned width = ConstantIntRanges::getStorageBitwidth(getType());
  unsigned need = llvm::bit_width(uint64_t(getLanes() - 1));
  if (need > width)
    return emitOpError("elements of ") << width << " bits cannot hold lane " << getLanes() - 1;
  return success();
}

/// Each element is a lane's number: below the `lanes` the op states.
void LaneIdOp::inferResultRanges(ArrayRef<ConstantIntRanges>, SetIntRangeFn setResultRange) {
  unsigned width = ConstantIntRanges::getStorageBitwidth(getType());
  setResultRange(getResult(), ConstantIntRanges::fromUnsigned(APInt::getZero(width),
                                                              APInt(width, getLanes() - 1)));
}

/// A program's number is below its axis's extent, which is at most the largest i32, so the number is at most
/// one less: no launch grid is assumed.
void ProgramIdOp::inferResultRanges(ArrayRef<ConstantIntRanges>, SetIntRangeFn setResultRange) {
  unsigned width = ConstantIntRanges::getStorageBitwidth(getType());
  setResultRange(getResult(), ConstantIntRanges::fromSigned(APInt::getZero(width),
                                                            APInt::getSignedMaxValue(width) - 1));
}

/// A bank view is the buffer it is made from, seen with a lane's bank's strides.
Value BankViewOp::getViewSource() { return getSource(); }
