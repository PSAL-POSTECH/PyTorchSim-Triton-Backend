#include "PyTorchSim/PyTorchSimOps.h"
#include "PyTorchSim/PyTorchSimDialect.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"

using namespace mlir;
using namespace pytorchsim;

#define GET_OP_CLASSES
#include "PyTorchSim/PyTorchSimOps.cpp.inc"

// A chunk bounded on an axis its subview covers only pads: the bounds are static and miss the subview.
static LogicalResult verifyPadChunk(TransferOp op, ArrayAttr box) {
  if (!op.getBoundedDims())
    return success();
  auto subviews = subview.getAsRange<DenseI64ArrayAttr>();
  for (auto [i, axis] : llvm::enumerate(op.getBoundedDims()->getAsRange<IntegerAttr>())) {
    int64_t d = axis.getInt();
    if (d < 0 || d >= (int64_t)subview.size())
      continue;
    ArrayRef<int64_t> lohi = (*std::next(subviews.begin(), d)).asArrayRef();
    if (lohi.empty())
      continue;
    APInt lo, hi;
    if (!matchPattern(op.getBounds()[2 * i], m_ConstantInt(&lo)) ||
        !matchPattern(op.getBounds()[2 * i + 1], m_ConstantInt(&hi)) ||
        std::max(lo.getSExtValue(), lohi[0]) < std::min(hi.getSExtValue(), lohi[1]))
      return op.emitOpError("axis ") << d << " has a subview and bounds, and its bounds are not a "
             << "static one missing the subview, which is the only one a chunk can state";
  }
  return success();
}

// A delinearize's basis per tile axis: (radix, stride, modulus, phase) records, the outermost radix 0,
// every inner one above 1, a phase only on a wrapping element, the inner stride the axis's dram_strides entry.
static LogicalResult verifyDelinearize(TransferOp op, ArrayAttr cut) {
  auto shaped = dyn_cast<ShapedType>(op.getSram().getType());
  ArrayAttr strides = op.getDramStrides();
  if (shaped && shaped.hasRank() && delinearize.size() != (size_t)std::max<int64_t>(shaped.getRank(), 1))
    return op.emitOpError("delinearize has ") << delinearize.size() << " entries for a rank-"
           << shaped.getRank() << " tile";
  for (auto [d, entry] : llvm::enumerate(delinearize.getAsRange<DenseI64ArrayAttr>())) {
    ArrayRef<int64_t> v = entry.asArrayRef();
    if (v.empty())
      continue;
    if (v.size() % 4)
      return op.emitOpError("delinearize entry ") << d << " is not whole (radix, stride, modulus, phase) digits";
    for (size_t k = 0; k < v.size(); k += 4)
      if ((k == 0 ? v[k] != 0 : v[k] < 2) || v[k + 2] < 0 || (v[k + 2] == 0 && v[k + 3] != 0))
        return op.emitOpError("delinearize entry ") << d << " basis element " << k / 4
               << " is not an outermost radix 0, an inner radix above 1, and a phase only where it wraps";
    if (d >= strides.size() || cast<IntegerAttr>(strides[d]).getInt() != v[v.size() - 3])
      return op.emitOpError("delinearize entry ") << d << "'s inner digit does not step the axis's dram_strides entry";
  }
  return success();
}

LogicalResult TransferOp::verify() {
  Type sram = getSram().getType();
  if (!isa<TensorType>(sram) && !isa<BaseMemRefType>(sram))
    return emitOpError("scratchpad side must be a tensor or a memref, got ")
           << sram;
  if (getNumResults() == 1 && getTile().getType() != sram)
    return emitOpError("the tile it yields is not the type it was handed");
  size_t masked = getBoundedDims() ? getBoundedDims()->size() : 0;
  if (getBounds().size() != 2 * masked)
    return emitOpError("carries ") << getBounds().size() << " bounds for "
           << masked << " bounded dims; each takes a low and a high";
  size_t strided = getDynStrideAxes() ? getDynStrideAxes()->size() : 0;
  if (getDynStrides().size() != strided)
    return emitOpError("carries ") << getDynStrides().size()
           << " runtime strides for " << strided << " dyn_stride_axes";
  if (getDynPad() && !masked)
    return emitOpError("a runtime fill with no masked axis fills nothing");
  if (bool(getGatherIndices()) != bool(getOffsetStride()))
    return emitOpError("an index and the stride it is read at come together");
  if (!getGatherIndices() && (getDynOffsetStride() || getGatherDim()))
    return emitOpError("states how an index is read but has no index");
  if (auto cut = getDelinearizeAttr())
    if (failed(verifyDelinearize(*this, cut)))
      return failure();
  if (auto box = getSubviewAttr()) {
    if (getDelinearizeAttr())
      return emitOpError("a piece of a cut transfer is not cut again");
    auto shaped = dyn_cast<ShapedType>(sram);
    if (shaped && shaped.hasRank() && subview.size() != (size_t)std::max<int64_t>(shaped.getRank(), 1))
      return emitOpError("subview has ") << box.size() << " entries for a rank-"
             << shaped.getRank() << " tile";
    for (auto [d, entry] : llvm::enumerate(box.getAsRange<DenseI64ArrayAttr>())) {
      ArrayRef<int64_t> lohi = entry.asArrayRef();
      if (lohi.empty())
        continue;
      int64_t extent = shaped && shaped.hasRank() && shaped.getRank() ? shaped.getDimSize(d) : 1;
      if (lohi.size() != 2 || lohi[0] < 0 || lohi[0] >= lohi[1] ||
          (!ShapedType::isDynamic(extent) && lohi[1] > extent))
        return emitOpError("subview entry ") << d << " is not a [lo, hi] inside the axis";
    }
    if (failed(verifyPadChunk(*this, box)))
      return failure();
  }
  return success();
}

LogicalResult WaitOp::verify() {
  APInt amount;
  if (matchPattern(getAmount(), m_ConstantInt(&amount)) && !amount.isStrictlyPositive())
    return emitOpError("waits for ") << amount.getSExtValue()
           << " elements; a transfer signalling its semaphore moves at least one";
  for (Value v : getInFlightBuffers()) {
    auto space = dyn_cast_or_null<IntegerAttr>(cast<BaseMemRefType>(v.getType()).getMemorySpace());
    if (!space || space.getInt() != kScratchpadSpace)
      return emitOpError("lands in ") << v.getType() << ", which is not a scratchpad buffer";
  }
  return success();
}

MutableOperandRange TransferOp::getDpsInitsMutable() {
  if (getDirection() == Direction::store)
    return MutableOperandRange(getOperation(), 0, 0);
  return getSramMutable();
}

using EffectList = SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>;

static void addOnBuffer(EffectList &effects, MemoryEffects::Effect *effect, OpOperand &o) {
  if (isa<BaseMemRefType>(o.get().getType()))
    effects.emplace_back(effect, &o, SideEffects::DefaultResource::get());
}

/// Signals its semaphore in every form. A load reads `dram` and writes a buffer `sram`; a store
/// reads a buffer `sram` and writes `dram`; a buffer `gather_indices` is read. A tensor `sram` is a value,
/// not memory, and the scalars are no memory at all.
void TransferOp::getEffects(EffectList &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), Semaphore::get());
  bool load = getDirection() == Direction::load;
  MemoryEffects::Effect *read = MemoryEffects::Read::get(), *write = MemoryEffects::Write::get();
  effects.emplace_back(load ? read : write, &getDramMutable(), SideEffects::DefaultResource::get());
  addOnBuffer(effects, load ? write : read, getSramMutable());
  for (OpOperand &o : getGatherIndicesMutable())
    addOnBuffer(effects, read, o);
}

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

/// Each form's operands, `rank` against them, and a capacity of one positive entry per dim
/// where the record holds an array.
LogicalResult RuntimeAttributeOp::verify() {
  StringRef form = getForm();
  int64_t rank = getRank(), n = getIndices().size(), e = getExtents().size();
  bool value = bool(getValue()), source = bool(getSource()), base = bool(getBase());
  bool result = getNumResults() == 1, strides = bool(getStridesAttr());
  if (getId() < 0 || rank < 0)
    return emitOpError("id and rank are not negative");
  if (result && value && getResult().getType() != getValue().getType())
    return emitOpError("yields another type than the value it records");
  if (form == "S" && !(value && result && !source && !base && !n && !e && rank == 0))
    return emitOpError("S records a value of rank 0 and yields it, and nothing else");
  if (form == "R" && !(value && result && !source && !base && !e && n == rank))
    return emitOpError("R yields its value at one index per dim of its record");
  if (form == "A" && !(source && base && !value && !result && !n && e == rank && strides &&
                       (int64_t)getStridesAttr().size() == rank))
    return emitOpError("A reads `source` from `base` at one extent and stride per dim");
  if (form == "G" && !(source && !base && !value && !result && n == e && e <= rank))
    return emitOpError("G snapshots `source` at one trip index per leading extent");
  if (form != "S" && form != "R" && form != "A" && form != "G")
    return emitOpError("form is one of S, A, G, R, not ") << form;
  if (form == "A" || form == "G") {
    auto cap = getCapacityAttr();
    if (!cap || (int64_t)cap.size() != rank || llvm::any_of(cap.asArrayRef(), [](int64_t c) { return c < 1; }))
      return emitOpError("an array record states a positive capacity per dim");
  }
  return success();
}

/// A record writes the run's record of its id, an A or G one reading its source; an R reads it.
void RuntimeAttributeOp::getEffects(EffectList &effects) {
  StringRef form = getForm();
  if (form == "R") {
    effects.emplace_back(MemoryEffects::Read::get(), RuntimeAttribute::get());
    return;
  }
  effects.emplace_back(MemoryEffects::Write::get(), RuntimeAttribute::get());
  for (OpOperand &o : getSourceMutable())
    effects.emplace_back(MemoryEffects::Read::get(), &o, SideEffects::DefaultResource::get());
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
