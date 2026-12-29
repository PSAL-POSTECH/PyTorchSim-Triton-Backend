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

/// One trip index per leading extent, at most one per dim, bounds in pairs, and a positive capacity per dim.
LogicalResult RuntimeAttributeIndexOp::verify() {
  int64_t rank = getRank();
  if (failed(checkRecord(*this, getId(), rank)))
    return failure();
  if (getIndices().size() != getExtents().size() || (int64_t)getExtents().size() > rank)
    return emitOpError("an index record snapshots `source` at one trip index per leading extent");
  if (getBounds().size() % 2)
    return emitOpError("a bounded dim of its gather takes a low and a high");
  return checkCapacity(*this, getCapacityAttr(), rank);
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
