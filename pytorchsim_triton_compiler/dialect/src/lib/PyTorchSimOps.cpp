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
  if (auto maps = getIndexingMaps()) {
    if (maps->size() != 3)
      return emitOpError("states a map for each of a, b and init");
    ShapedType types[] = {a, b, c};
    for (auto [map, type] : llvm::zip(maps->getAsValueRange<AffineMapAttr>(), types))
      if (map.getNumResults() != type.getRank())
        return emitOpError("states a map of another rank than its operand");
    return success();
  }
  if (r < 2 || a.getRank() != r || b.getRank() != r)
    return emitOpError("a, b and init share one rank of two or more");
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

/// The body takes an element of the product, of each input and output, and an index per axis, and yields the outputs'.
LogicalResult FusedDotOp::verify() {
  auto init = cast<ShapedType>(getInit().getType());
  if (init.getRank() != 2)
    return emitOpError("the product has two axes");
  if (getConsumerMaps().size() != getOuts().size() + getIns().size())
    return emitOpError("states a map for each of outs and ins");
  SmallVector<Type> types = {init.getElementType()};
  for (ValueRange values : {ValueRange(getIns()), ValueRange(getOuts())})
    for (Type t : values.getTypes())
      types.push_back(cast<ShapedType>(t).getElementType());
  types.append(2, IndexType::get(getContext()));
  if (getBody().front().getArgumentTypes() != TypeRange(types))
    return emitOpError("the body takes an element of the product, of each of ins and outs, and two indices");
  auto yield = dyn_cast<YieldOp>(getBody().front().getTerminator());
  if (!yield || yield.getValues().getTypes() != TypeRange(types).slice(1 + getIns().size(), getOuts().size()))
    return emitOpError("the body yields an element of each of outs");
  return success();
}

/// Occupies the systolic array in every form; on buffers reads `a`, `b` and `ins`, adds into `init` and writes `outs`.
void FusedDotOp::getEffects(EffectList &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), UnitState::get());
  addOnBuffer(effects, MemoryEffects::Read::get(), getAMutable());
  addOnBuffer(effects, MemoryEffects::Read::get(), getBMutable());
  addOnBuffer(effects, MemoryEffects::Read::get(), getInitMutable());
  addOnBuffer(effects, MemoryEffects::Write::get(), getInitMutable());
  for (OpOperand &o : getInsMutable())
    addOnBuffer(effects, MemoryEffects::Read::get(), o);
  for (OpOperand &o : getOutsMutable())
    addOnBuffer(effects, MemoryEffects::Write::get(), o);
}

/// Occupies the unit that carries it in every form; on buffers reads `src` and writes `dst`, which
/// it also reads `into_window`, where it leaves the rest of `dst` as it was.
void ConvertLayoutOp::getEffects(EffectList &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), UnitState::get());
  addOnBuffer(effects, MemoryEffects::Read::get(), getSrcMutable());
  if (getIntoWindow())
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

/// Occupies the units that carry it in every form; on buffers reads `src` and `index` and writes part
/// of `init`, which it also reads since the elements no index names stay.
void ScatterOp::getEffects(EffectList &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), UnitState::get());
  addOnBuffer(effects, MemoryEffects::Read::get(), getSrcMutable());
  addOnBuffer(effects, MemoryEffects::Read::get(), getIndexMutable());
  addOnBuffer(effects, MemoryEffects::Read::get(), getInitMutable());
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

/// The result's elements hold every lane's number, lanes - 1 the largest, unsigned.
LogicalResult LaneIdOp::verify() {
  unsigned width = ConstantIntRanges::getStorageBitwidth(getType());
  unsigned need = llvm::bit_width(uint64_t(getLanes() - 1));
  if (need > width)
    return emitOpError("elements of ") << width << " bits cannot hold lane " << getLanes() - 1;
  return success();
}

/// A bank view is the buffer it is made from, seen with a lane's bank's strides.
Value BankViewOp::getViewSource() { return getSource(); }

/// A padded view is the buffers whose rows it has, but for its zeros; its first lanes are the first one's.
Value PaddedViewOp::getViewSource() { return getSources().front(); }

/// Each source is [lanes, rows] of the view's elements with its share's lanes, and has every row within its bounds.
LogicalResult PaddedViewOp::verify() {
  auto view = cast<MemRefType>(getView().getType());
  ArrayRef<int64_t> starts = getStarts(), strides = getStrides(), bounds = getBounds();
  int64_t count = getSources().size(), axes = view.getRank() - 1;
  if (!count || axes < 1 || view.getDimSize(0) % count)
    return emitOpError("shares ") << (axes < 0 ? 0 : view.getDimSize(0)) << " lanes among " << count << " sources";
  if (int64_t(starts.size()) != count || int64_t(strides.size()) != axes || int64_t(bounds.size()) != 2 * axes * count)
    return emitOpError("states a stride for each axis past the lanes', and for each source a start and a low and a "
                       "high for each of those axes");
  for (int64_t k = 0; k < count; ++k) {
    auto source = cast<MemRefType>(getSources()[k].getType());
    if (source.getRank() != 2 || source.getDimSize(0) < (k + 1) * (view.getDimSize(0) / count) ||
        source.getElementType() != view.getElementType())
      return emitOpError("a source is not [lanes, rows] of the view's elements with the lanes of its share");
    int64_t first = starts[k], last = starts[k];
    for (int64_t axis = 0; axis < axes; ++axis) {
      int64_t low = bounds[2 * (k * axes + axis)], high = bounds[2 * (k * axes + axis) + 1];
      if (low < 0 || low >= high || high > view.getDimSize(axis + 1))
        return emitOpError("bounds [") << low << ", " << high << ") of an axis of " << view.getDimSize(axis + 1);
      if (strides[axis] < 0)
        return emitOpError("a stride of ") << strides[axis];
      first += low * strides[axis];
      last += (high - 1) * strides[axis];
    }
    if (first < 0 || last >= source.getDimSize(1))
      return emitOpError("has rows ") << first << " to " << last << " of a source of " << source.getDimSize(1);
  }
  return success();
}
