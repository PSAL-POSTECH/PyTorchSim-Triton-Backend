// What an integer of the kernel can be, for the passes that ask how far an access reaches (support/liveness.py).
#include "PyTorchSim/Intervals.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include <algorithm>

using namespace mlir;

namespace pytorchsim {

constexpr int kMaxDepth = 64;

std::optional<Interval> intervalOf(Value v, const Known &known, int depth) {
  if (auto it = known.values.find(v); it != known.values.end())
    return it->second;
  Operation *op = v.getDefiningOp();
  if (!op || depth > kMaxDepth)
    return std::nullopt;
  if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
    auto value = dyn_cast<IntegerAttr>(constant.getValue());
    if (!value || value.getValue().getBitWidth() > 64)
      return std::nullopt;
    Integer c = value.getValue().getSExtValue();
    return Interval{c, c};
  }
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp, arith::ExtUIOp>(op))
    return intervalOf(op->getOperand(0), known, depth + 1);
  if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::MinSIOp, arith::MaxSIOp, arith::DivSIOp, arith::RemSIOp,
           arith::DivUIOp, arith::RemUIOp>(op))
    return std::nullopt;
  std::optional<Interval> a = intervalOf(op->getOperand(0), known, depth + 1);
  std::optional<Interval> b = intervalOf(op->getOperand(1), known, depth + 1);
  if (!a || !b)
    return std::nullopt;
  bool over = false;
  auto add = [&](Integer x, Integer y) { Integer r; over |= __builtin_add_overflow(x, y, &r); return r; };
  auto sub = [&](Integer x, Integer y) { Integer r; over |= __builtin_sub_overflow(x, y, &r); return r; };
  auto mul = [&](Integer x, Integer y) { Integer r; over |= __builtin_mul_overflow(x, y, &r); return r; };
  auto exact = [&](Integer low, Integer high) { return over ? std::nullopt : std::optional<Interval>({low, high}); };
  if (isa<arith::AddIOp>(op)) {
    Integer low = add(a->first, b->first), high = add(a->second, b->second);
    return exact(low, high);
  }
  if (isa<arith::SubIOp>(op)) {
    Integer low = sub(a->first, b->second), high = sub(a->second, b->first);
    return exact(low, high);
  }
  if (isa<arith::MulIOp>(op)) {
    Integer corners[] = {mul(a->first, b->first), mul(a->first, b->second), mul(a->second, b->first),
                         mul(a->second, b->second)};
    return exact(*std::min_element(corners, corners + 4), *std::max_element(corners, corners + 4));
  }
  if (isa<arith::MinSIOp>(op))
    return Interval{std::min(a->first, b->first), std::min(a->second, b->second)};
  if (isa<arith::MaxSIOp>(op))
    return Interval{std::max(a->first, b->first), std::max(a->second, b->second)};
  if (a->first < 0 || b->first <= 0)
    return std::nullopt;
  if (isa<arith::DivSIOp, arith::DivUIOp>(op))
    return Interval{a->first / b->second, a->second / b->first};
  return Interval{0, std::min(a->second, b->second - 1)};
}

} // namespace pytorchsim
