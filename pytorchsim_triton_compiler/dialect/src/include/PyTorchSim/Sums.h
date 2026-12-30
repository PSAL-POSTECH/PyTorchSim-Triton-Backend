#ifndef PYTORCHSIM_SUMS_H
#define PYTORCHSIM_SUMS_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace pytorchsim {

/// A sum of leaves times constants, sorted by leaf, none times 0, and a constant.
struct Sum {
  /// A value (-1), or what the layout of the memref it is leaves dynamic: a dimension's stride, or, at its rank, the
  /// offset.
  using Leaf = std::pair<const void *, int>;
  std::vector<std::pair<Leaf, int64_t>> terms;
  int64_t constant = 0;

  void add(const Sum &other, int64_t times);
};

/// Integer values as sums over arith's add, subtract and multiply by a constant; any other value is a leaf (the
/// reading of support/ir_utils.py's linear).
class Sums {
public:
  Sums() = default;
  Sums(const Sums &) = delete;
  const Sum &of(mlir::Value v);

private:
  Sum read(mlir::Value v);
  llvm::DenseMap<mlir::Value, std::unique_ptr<Sum>> known;
};

} // namespace pytorchsim

#endif
