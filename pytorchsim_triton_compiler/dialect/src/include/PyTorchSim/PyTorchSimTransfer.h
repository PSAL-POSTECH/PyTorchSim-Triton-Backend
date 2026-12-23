#ifndef PYTORCHSIM_PYTORCHSIMTRANSFER_H
#define PYTORCHSIM_PYTORCHSIMTRANSFER_H

// What pytorchsim.transfer and togsim.transfer (and the two waits) share, one definition over the op class
// each dialect generates from PyTorchSimTransferOps.td: their verifiers, destination and effects.

#include "PyTorchSim/PyTorchSimOps.h"
#include "mlir/IR/Matchers.h"

namespace pytorchsim {

using EffectList = llvm::SmallVectorImpl<mlir::SideEffects::EffectInstance<mlir::MemoryEffects::Effect>>;

inline void addOnBuffer(EffectList &effects, mlir::MemoryEffects::Effect *effect, mlir::OpOperand &o) {
  if (mlir::isa<mlir::BaseMemRefType>(o.get().getType()))
    effects.emplace_back(effect, &o, mlir::SideEffects::DefaultResource::get());
}

using namespace mlir;

// A chunk bounded on an axis its subview covers only pads: the bounds are static and miss the subview.
template <typename T>
LogicalResult verifyPadChunk(T op, ArrayAttr subview) {
  if (!op.getBoundedDims())
    return success();
  auto subviews = subview.getAsRange<DenseI64ArrayAttr>();
  for (auto [i, axis] : llvm::enumerate(op.getBoundedDims()->template getAsRange<IntegerAttr>())) {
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
template <typename T>
LogicalResult verifyDelinearize(T op, ArrayAttr delinearize) {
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

template <typename T>
LogicalResult verifyTransfer(T op) {
  Type sram = op.getSram().getType();
  if (!isa<TensorType>(sram) && !isa<BaseMemRefType>(sram))
    return op.emitOpError("scratchpad side must be a tensor or a memref, got ")
           << sram;
  if (op.getNumResults() == 1 && op.getTile().getType() != sram)
    return op.emitOpError("the tile it yields is not the type it was handed");
  size_t masked = op.getBoundedDims() ? op.getBoundedDims()->size() : 0;
  if (op.getBounds().size() != 2 * masked)
    return op.emitOpError("carries ") << op.getBounds().size() << " bounds for "
           << masked << " bounded dims; each takes a low and a high";
  size_t strided = op.getDynStrideAxes() ? op.getDynStrideAxes()->size() : 0;
  if (op.getDynStrides().size() != strided)
    return op.emitOpError("carries ") << op.getDynStrides().size()
           << " runtime strides for " << strided << " dyn_stride_axes";
  if (op.getDynPad() && !masked)
    return op.emitOpError("a runtime pad with no bounded dim pads nothing");
  if (bool(op.getGatherIndices()) != bool(op.getOffsetStride()))
    return op.emitOpError("gather indices and the stride they are read at come together");
  if (!op.getGatherIndices() && (op.getDynOffsetStride() || op.getGatherDim()))
    return op.emitOpError("states how gather indices are read but has none");
  if (!op.getGatherIndices() && op.getRuntimeAttribute())
    return op.emitOpError("names the record of its gather indices but has none");
  if (auto delinearize = op.getDelinearizeAttr())
    if (failed(verifyDelinearize(op, delinearize)))
      return failure();
  if (auto subview = op.getSubviewAttr()) {
    if (op.getDelinearizeAttr())
      return op.emitOpError("a chunk of a delinearized transfer is not delinearized again");
    auto shaped = dyn_cast<ShapedType>(sram);
    if (shaped && shaped.hasRank() && subview.size() != (size_t)std::max<int64_t>(shaped.getRank(), 1))
      return op.emitOpError("subview has ") << subview.size() << " entries for a rank-"
             << shaped.getRank() << " tile";
    for (auto [d, entry] : llvm::enumerate(subview.template getAsRange<DenseI64ArrayAttr>())) {
      ArrayRef<int64_t> lohi = entry.asArrayRef();
      if (lohi.empty())
        continue;
      int64_t extent = shaped && shaped.hasRank() && shaped.getRank() ? shaped.getDimSize(d) : 1;
      if (lohi.size() != 2 || lohi[0] < 0 || lohi[0] >= lohi[1] ||
          (!ShapedType::isDynamic(extent) && lohi[1] > extent))
        return op.emitOpError("subview entry ") << d << " is not a [lo, hi] inside the axis";
    }
    if (failed(verifyPadChunk(op, subview)))
      return failure();
  }
  return success();
}


template <typename T>
LogicalResult verifyWait(T op) {
  APInt amount;
  if (matchPattern(op.getAmount(), m_ConstantInt(&amount)) && !amount.isStrictlyPositive())
    return op.emitOpError("waits for ") << amount.getSExtValue()
           << " elements; a transfer signalling its semaphore moves at least one";
  for (Value v : op.getInFlightBuffers()) {
    Attribute space = cast<BaseMemRefType>(v.getType()).getMemorySpace();
    auto number = dyn_cast_or_null<IntegerAttr>(space);
    if (space && (!number || number.getInt() != kScratchpadSpace))
      return op.emitOpError("names ") << v.getType() << ", which is a buffer of neither DRAM nor the scratchpad";
  }
  return success();
}

template <typename T>
MutableOperandRange transferDpsInits(T op) {
  if (op.getDirection() == Direction::store)
    return MutableOperandRange(op.getOperation(), 0, 0);
  return op.getSramMutable();
}

/// Signals its semaphore in every form. A load reads `dram` and writes a buffer `sram`; a store
/// reads a buffer `sram` and writes `dram`; a buffer `gather_indices` is read. One whose indices are pointers
/// reaches any DRAM, which no operand names, and one its record states (`runtime_attribute`) reads that record. A
/// tensor `sram` is a value, not memory, and the scalars are no memory at all.
template <typename T>
void transferEffects(T op, EffectList &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), Semaphore::get());
  bool load = op.getDirection() == Direction::load;
  MemoryEffects::Effect *read = MemoryEffects::Read::get(), *write = MemoryEffects::Write::get();
  effects.emplace_back(load ? read : write, &op.getDramMutable(), SideEffects::DefaultResource::get());
  if ((int64_t)op.getDramArg() == kDramArgPointerTile)
    effects.emplace_back(load ? read : write, SideEffects::DefaultResource::get());
  addOnBuffer(effects, load ? write : read, op.getSramMutable());
  for (OpOperand &o : op.getGatherIndicesMutable())
    addOnBuffer(effects, read, o);
  if (op.getRuntimeAttribute())
    effects.emplace_back(read, RuntimeAttribute::get());
}

} // namespace pytorchsim

#endif
