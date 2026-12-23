#ifndef PYTORCHSIM_INTERVALS_H
#define PYTORCHSIM_INTERVALS_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"

#include <optional>
#include <utility>

namespace pytorchsim {

using Integer = __int128; ///< a bound of an interval: what arith makes of 64-bit constants, exactly
using Interval = std::pair<Integer, Integer>;

/// The interval, inclusive, of each value something is known of: a program id within the launch grid, a loop's counter.
struct Known {
  llvm::DenseMap<mlir::Value, Interval> values;
};

/// (low, high), inclusive, of the integer `v`, or none: constants, what `known` says, and what arith's add, sub, mul, min,
/// max, and div and rem of non-negatives by positives make of them. An over-estimate: the two sides of an op are taken
/// apart, so `x - x` is not 0. None too where a bound is past 128 bits.
std::optional<Interval> intervalOf(mlir::Value v, const Known &known, int depth = 0);

} // namespace pytorchsim

#endif
