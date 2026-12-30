#ifndef PYTORCHSIM_BLOCKGRAPH_H
#define PYTORCHSIM_BLOCKGRAPH_H

#include "PyTorchSim/Sums.h"

#include "mlir/IR/Operation.h"

#include <array>
#include <map>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace pytorchsim {

/// `length` bytes from `start` on along `line`: a number for one base and one variable part of the address, so that two
/// spans of a line are told apart by their bytes and two of different lines are not.
struct Span {
  int line;
  int64_t start, length;
};

/// The bytes the accesses of a block take, from its memrefs' types and its index values.
class Spans {
public:
  /// The span of `count` elements along the last dimension of the memref operand `base` of `op`, from the indices
  /// behind it, or, of an op with an affine "map", from what the map gives of the operands behind it, all constants.
  /// None where the address or the layout is not known as a sum.
  std::optional<Span> of(mlir::Operation *op, int base, int64_t count);

  /// The span of `count` elements of `width` bytes, the first `first` elements past `offset`, in the buffer of `view`.
  Span at(mlir::Value view, mlir::Value offset, int64_t first, int64_t count, int64_t width);

private:
  struct Layout {
    mlir::Value base;
    bool known;
    llvm::SmallVector<int64_t> strides;
    int64_t offset, width;
  };
  const Layout &layoutOf(mlir::Value view);
  int lineOf(mlir::Value base, const Sum &address);

  Sums sums;
  llvm::DenseMap<mlir::Value, std::unique_ptr<Layout>> layouts;
  std::map<std::pair<const void *, decltype(Sum::terms)>, int> lines;
};

/// Which ops of a block stay behind which (generic_sched/order.py graph): the ops are added in program order, each with
/// what it touches.
class BlockGraph {
public:
  enum Mode { Read, Signal, Alone }; ///< two reads commute, and two signals
  struct Use {
    int family, key; ///< key -1: every key of the family
    Mode mode;
  };
  using Lanes = std::vector<uint64_t>; ///< a set of lanes, as the bits of its words, the lowest first
  struct Access {
    int root;
    std::optional<Span> span; ///< none: the whole buffer
    bool writes;
    std::optional<Lanes> lanes; ///< those of the tile it touches; none: every one, or that is not known
  };
  static constexpr int Any = 0; ///< the root of an access whose buffer is not known

  explicit BlockGraph(std::vector<std::vector<int>> reads) : preds(std::move(reads)) { partners[Any] = {Any}; }

  /// States that the buffer `root`, not met before, may be the memory of `others`, met before.
  void root(int root, const std::vector<int> &others);
  /// Op `i` stays behind the ops `others`.
  void behind(int i, const std::vector<int> &others);
  /// Op `i` has effects that are not known: it keeps its order with every op that touches anything.
  void unknown(int i);
  /// Op `i` uses `uses` and accesses `accesses`; `began`: its accesses began before the block, so that no op ahead of
  /// it conflicts with them.
  void touch(int i, const std::vector<Use> &uses, const std::vector<Access> &accesses, bool began);
  /// Per op the ops it stays behind, ascending.
  std::vector<std::vector<int>> take();

private:
  struct Resource {
    std::optional<Mode> mode;
    std::vector<int> group, before; ///< the uses of its mode since the last of another, and those before them
  };
  struct Family {
    std::vector<int> every; ///< the last use of every key
    std::unordered_map<int, Resource> keys;
  };
  struct Runs {
    std::vector<std::tuple<int64_t, int, int64_t>> sorted; ///< (start, op, length)
    int64_t longest = 0;
  };
  /// The accesses of one buffer since the last write of all of it; reads at 0, writes at 1. The writes of some lanes
  /// alone are kept apart from the others.
  struct Buffer {
    std::vector<int> all[2], whole[2];
    std::map<int, std::array<Runs, 2>> lines;
    std::vector<std::pair<int, Lanes>> parts;

    void meet(const Access &a, std::vector<int> &out) const;
    void add(int i, const Access &a);
  };

  std::vector<std::vector<int>> preds;
  std::unordered_map<int, std::vector<int>> partners;
  std::unordered_map<int, Family> families;
  std::unordered_map<int, Buffer> buffers;
  std::vector<int> since; ///< the ops that touch something since the last of unknown effects
  int lastUnknown = -1;
};

} // namespace pytorchsim

#endif
