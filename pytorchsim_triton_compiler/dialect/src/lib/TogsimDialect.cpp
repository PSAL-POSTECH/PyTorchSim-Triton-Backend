#include "PyTorchSim/TogsimDialect.h"
#include "PyTorchSim/PyTorchSimTransfer.h"
#include "PyTorchSim/TogsimOps.h"

using namespace mlir;
using namespace togsim;

#include "PyTorchSim/TogsimOpsDialect.cpp.inc"

#define GET_OP_CLASSES
#include "PyTorchSim/TogsimOps.cpp.inc"

/// The shared checks, then the record's own: its code in one block, and a walk of as many strides as dims, of which
/// `lead` stand ahead of the tile and one, `lane_dim`, is the lanes'.
LogicalResult TransferOp::verify() {
  if (failed(pytorchsim::verifyTransfer(*this)))
    return failure();
  if (!getCode().hasOneBlock())
    return emitOpError("holds its code in exactly one block");
  size_t dims = getDims().size();
  if (getStrides().size() != dims)
    return emitOpError("walks ") << dims << " dims with " << getStrides().size() << " strides";
  if (getLead() < 0 || (size_t)getLead() > dims)
    return emitOpError("states ") << getLead() << " leading dims of a walk of " << dims;
  if (getLaneDim() < 0 || (size_t)getLaneDim() >= dims)
    return emitOpError("states lane dim ") << getLaneDim() << " of a walk of " << dims << " dims";
  return success();
}

LogicalResult WaitOp::verify() { return pytorchsim::verifyWait(*this); }

/// An id and a rank that are not negative; the shared start of every record's check.
static LogicalResult checkRecord(Operation *op, int64_t id, int64_t rank) {
  if (id < 0 || rank < 0)
    return op->emitOpError("id and rank are not negative");
  return success();
}

/// One trip per dim of the record it is an element of.
LogicalResult RuntimeAttributeValueOp::verify() {
  if (failed(checkRecord(*this, getId(), getRank())))
    return failure();
  if ((int64_t)getTrips().size() != getRank())
    return emitOpError("records a value at one trip per dim of its record");
  return success();
}

/// One trip index per leading extent, at most one per dim, bounds in pairs, and a positive capacity per dim.
LogicalResult RuntimeAttributeIndexOp::verify() {
  int64_t rank = getRank();
  if (failed(checkRecord(*this, getId(), rank)))
    return failure();
  if (getIndices().size() != getExtents().size() || (int64_t)getExtents().size() > rank)
    return emitOpError("an index record snapshots `source` at one trip index per leading extent");
  if (getBounds().size() % 2)
    return emitOpError("a bounded dim of its gather takes a low and a high");
  ArrayRef<int64_t> capacity = getCapacity();
  if ((int64_t)capacity.size() != rank || llvm::any_of(capacity, [](int64_t c) { return c < 1; }))
    return emitOpError("an index record states a positive capacity per dim");
  return success();
}

MutableOperandRange TransferOp::getDpsInitsMutable() { return pytorchsim::transferDpsInits(*this); }

void TransferOp::getEffects(pytorchsim::EffectList &effects) { pytorchsim::transferEffects(*this, effects); }

void AccessOp::getEffects(pytorchsim::EffectList &effects) {
  bool load = getDirection() == pytorchsim::Direction::load;
  MemoryEffects::Effect *read = MemoryEffects::Read::get(), *write = MemoryEffects::Write::get();
  pytorchsim::addOnBuffer(effects, load ? read : write, getBufferMutable());
}

void TogsimDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "PyTorchSim/TogsimOps.cpp.inc"
      >();
}
