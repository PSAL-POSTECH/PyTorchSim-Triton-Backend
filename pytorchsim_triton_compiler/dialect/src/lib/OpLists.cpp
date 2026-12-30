// What the unit scheduler (generic_sched) asks of every op of a block at once: which are alike, whose results each reads, where
// each stands.
#include "PyTorchSim/OpLists.h"
#include "PyTorchSim-c/Dialects.h"

#include "mlir/CAPI/IR.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"

#include <algorithm>
#include <unordered_map>

using namespace mlir;

namespace {
using Form = std::vector<const void *>;
struct FormHash {
  size_t operator()(const Form &form) const { return llvm::hash_combine_range(form.begin(), form.end()); }
};
} // namespace

extern "C" void pytorchsimOpForms(const MlirOperation *ops, int n, int *forms) {
  std::unordered_map<Form, int, FormHash> met;
  int next = 0;
  Form form;
  for (int i = 0; i < n; ++i) {
    Operation *op = unwrap(ops[i]);
    if (op->getNumRegions()) {
      forms[i] = next++;
      continue;
    }
    form.assign({op->getName().getAsOpaquePointer(), op->getAttrDictionary().getAsOpaquePointer()});
    for (Value v : op->getOperands()) {
      Operation *maker = v.getDefiningOp();
      form.push_back(v.getType().getAsOpaquePointer());
      form.push_back(maker ? maker->getName().getAsOpaquePointer() : nullptr);
      // the first operand that is the same value
      form.push_back(reinterpret_cast<const void *>(
          std::distance(op->operand_begin(), llvm::find(op->getOperands(), v))));
    }
    form.push_back(nullptr); // no type: the results follow
    for (Type t : op->getResultTypes())
      form.push_back(t.getAsOpaquePointer());
    auto got = met.try_emplace(form, next);
    next += got.second;
    forms[i] = got.first->second;
  }
}

extern "C" void pytorchsimPositions(const MlirOperation *ops, int n, int *positions) {
  if (!n)
    return;
  llvm::DenseMap<Operation *, int> at;
  for (Operation &op : *unwrap(ops[0])->getBlock())
    at.try_emplace(&op, (int)at.size());
  for (int i = 0; i < n; ++i)
    positions[i] = at.lookup(unwrap(ops[i]));
}

std::vector<std::vector<int>> pytorchsim::readsWithin(const std::vector<MlirOperation> &ops) {
  llvm::DenseMap<Operation *, int> at;
  for (auto [i, op] : llvm::enumerate(ops))
    at.try_emplace(unwrap(op), (int)i);
  std::vector<std::vector<int>> out(ops.size());
  for (auto [i, op] : llvm::enumerate(ops)) {
    std::vector<int> &reads = out[i];
    unwrap(op)->walk([&, self = (int)i](Operation *x) {
      for (Value v : x->getOperands())
        if (Operation *maker = v.getDefiningOp())
          if (auto got = at.find(maker); got != at.end() && got->second != self)
            reads.push_back(got->second);
    });
    std::sort(reads.begin(), reads.end());
    reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
  }
  return out;
}
