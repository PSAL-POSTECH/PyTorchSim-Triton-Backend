#include "PyTorchSim/TogsimDialect.h"
#include "PyTorchSim/PyTorchSimTransfer.h"
#include "PyTorchSim/TogsimOps.h"

using namespace mlir;
using namespace togsim;

#include "PyTorchSim/TogsimOpsDialect.cpp.inc"

#define GET_OP_CLASSES
#include "PyTorchSim/TogsimOps.cpp.inc"

LogicalResult TransferOp::verify() { return pytorchsim::verifyTransfer(*this); }

LogicalResult WaitOp::verify() { return pytorchsim::verifyWait(*this); }

MutableOperandRange TransferOp::getDpsInitsMutable() { return pytorchsim::transferDpsInits(*this); }

void TransferOp::getEffects(pytorchsim::EffectList &effects) { pytorchsim::transferEffects(*this, effects); }

void TogsimDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "PyTorchSim/TogsimOps.cpp.inc"
      >();
}
