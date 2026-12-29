// The tensors a kernel finds, or leaves, in the scratchpad (kernel_spec.Arg.memory): the attributes their function
// arguments carry from the frontend on, the accesses of one, and the axes a tile repeats its elements along.
#pragma once
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::gpu {

inline constexpr llvm::StringLiteral kMemoryAttr = "pytorchsim.memory";
inline constexpr llvm::StringLiteral kSizesAttr = "pytorchsim.sizes";
inline constexpr llvm::StringLiteral kStridesAttr = "pytorchsim.strides";
inline constexpr llvm::StringLiteral kScratchpadMemory = "scratchpad";

// The function argument an address is computed from, through sums and ops that only carry it; null where it is none.
inline BlockArgument argumentOf(Value ptr) {
  while (Operation *def = ptr.getDefiningOp()) {
    if (!isa<AddPtrOp, ConvertLayoutOp, SplatOp, BroadcastOp, ExpandDimsOp, ReshapeOp, TransOp>(def))
      return {};
    ptr = def->getOperand(0);
  }
  return cast<BlockArgument>(ptr);
}

// The scratchpad argument the load or store `op` accesses, null for any other op or argument.
inline BlockArgument scratchpadArgumentOf(Operation *op) {
  Value ptr;
  if (auto load = dyn_cast_or_null<LoadOp>(op))
    ptr = load.getPtr();
  else if (auto store = dyn_cast_or_null<StoreOp>(op))
    ptr = store.getPtr();
  if (!ptr)
    return {};
  BlockArgument arg = argumentOf(ptr);
  auto func = arg ? dyn_cast<FunctionOpInterface>(arg.getOwner()->getParentOp()) : FunctionOpInterface();
  auto memory = func ? func.getArgAttrOfType<StringAttr>(arg.getArgNumber(), kMemoryAttr) : StringAttr();
  return memory && memory.getValue() == kScratchpadMemory ? arg : BlockArgument();
}

// An op whose element at an index is computed from its operands' at that index alone.
inline bool isElementwise(Operation *op) {
  return isa<AddPtrOp>(op) ||
         (OpTrait::hasElementwiseMappableTraits(op) && isMemoryEffectFree(op) && op->getNumResults() == 1);
}

// The dim of `op`'s source that dim `d` of its result is, for an op that only moves dims; -1 for the one it adds.
inline int sourceDim(ExpandDimsOp op, int d) {
  int axis = op.getAxis();
  return d == axis ? -1 : d - (d > axis);
}

// Whether every element of tile `v` along its dim `d` is the same, by what computes it.
inline bool isConstantAlong(Value v, int d) {
  if (cast<RankedTensorType>(v.getType()).getShape()[d] == 1)
    return true;
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  SplatElementsAttr k;
  if (isa<SplatOp>(def) || matchPattern(v, m_Constant(&k)))
    return true;
  if (auto wide = dyn_cast<BroadcastOp>(def))
    return isConstantAlong(wide.getSrc(), d);
  if (auto unit = dyn_cast<ExpandDimsOp>(def))
    return isConstantAlong(unit.getSrc(), sourceDim(unit, d));
  if (auto turned = dyn_cast<TransOp>(def))
    return isConstantAlong(turned.getSrc(), turned.getOrder()[d]);
  return isElementwise(def) && llvm::all_of(def->getOperands(), [&](Value o) {
    return !isa<RankedTensorType>(o.getType()) || isConstantAlong(o, d);
  });
}

}
