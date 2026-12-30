#include "PyTorchSim/Sums.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;

namespace pytorchsim {

void Sum::add(const Sum &other, int64_t times) {
  std::vector<std::pair<Leaf, int64_t>> out;
  auto a = terms.begin();
  auto b = other.terms.begin();
  while (a != terms.end() || b != other.terms.end()) {
    Leaf leaf = b == other.terms.end() || (a != terms.end() && a->first < b->first) ? a->first : b->first;
    int64_t k = 0;
    if (a != terms.end() && a->first == leaf)
      k += (a++)->second;
    if (b != other.terms.end() && b->first == leaf)
      k += times * (b++)->second;
    if (k)
      out.emplace_back(leaf, k);
  }
  terms = std::move(out);
  constant += times * other.constant;
}

const Sum &Sums::of(Value v) {
  if (auto it = known.find(v); it != known.end())
    return *it->second;
  auto got = std::make_unique<Sum>(read(v));
  return *known.try_emplace(v, std::move(got)).first->second;
}

Sum Sums::read(Value v) {
  Sum out;
  Operation *op = v.getDefiningOp();
  if (auto constant = dyn_cast_or_null<arith::ConstantOp>(op)) {
    if (auto number = dyn_cast<IntegerAttr>(constant.getValue());
        number && number.getValue().getSignificantBits() <= 64) {
      out.constant = number.getValue().getSExtValue();
      return out;
    }
  } else if (isa_and_nonnull<arith::AddIOp, arith::SubIOp>(op)) {
    out = of(op->getOperand(0));
    out.add(of(op->getOperand(1)), isa<arith::AddIOp>(op) ? 1 : -1);
    return out;
  } else if (isa_and_nonnull<arith::MulIOp>(op)) {
    const Sum &a = of(op->getOperand(0)), &b = of(op->getOperand(1));
    if (a.terms.empty() || b.terms.empty()) {
      bool right = b.terms.empty();
      out.add(right ? a : b, right ? b.constant : a.constant);
      return out;
    }
  }
  out.terms.push_back({{v.getAsOpaquePointer(), -1}, 1});
  return out;
}

} // namespace pytorchsim
