#ifndef PYTORCHSIM_OPLISTS_H
#define PYTORCHSIM_OPLISTS_H

#include "mlir-c/IR.h"

#include <vector>

namespace pytorchsim {

// Per op the others of `ops` (by position, ascending) whose results it, or an op in its regions, reads.
std::vector<std::vector<int>> readsWithin(const std::vector<MlirOperation> &ops);

} // namespace pytorchsim

#endif
