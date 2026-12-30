// The dependences of a block of the unit scheduler (generic_sched/order.py): which bytes an access takes, and which ops
// stay behind which.
#include "PyTorchSim/BlockGraph.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include <algorithm>
#include <climits>

using namespace mlir;

namespace pytorchsim {

/// The value whose aligned pointer an access through `v` counts its bytes from: `v`, or the buffer its views are of. A
/// view keeps its source's aligned pointer, and the offset and strides of its type count from that pointer (MLIR's
/// strided memref layout). memref.view alone moves the pointer: it is a base of its own.
static Value byteBase(Value v) {
  while (auto view = v.getDefiningOp<ViewLikeOpInterface>()) {
    Value source = view.getViewSource();
    auto to = dyn_cast<BaseMemRefType>(v.getType());
    auto from = dyn_cast<BaseMemRefType>(source.getType());
    if (isa<memref::ViewOp>(view) || view.getViewDest() != v || !to || !from ||
        to.getMemorySpace() != from.getMemorySpace())
      break;
    v = source;
  }
  return v;
}

const Spans::Layout &Spans::layoutOf(Value view) {
  std::unique_ptr<Layout> &kept = layouts[view];
  if (kept)
    return *kept;
  kept = std::make_unique<Layout>();
  Layout &l = *kept;
  l.base = byteBase(view);
  auto type = dyn_cast<MemRefType>(view.getType());
  bool sized = type && type.getElementType().isIntOrFloat() && type.getElementTypeBitWidth() % 8 == 0;
  l.known = sized && succeeded(type.getStridesAndOffset(l.strides, l.offset));
  l.width = l.known ? type.getElementTypeBitWidth() / 8 : 0;
  return l;
}

int Spans::lineOf(Value base, const Sum &address) {
  return lines.try_emplace({base.getAsOpaquePointer(), address.terms}, (int)lines.size()).first->second;
}

std::optional<Span> Spans::of(Operation *op, int base, int64_t count) {
  Value view = op->getOperand(base);
  const Layout &l = layoutOf(view);
  if (!l.known)
    return std::nullopt;
  size_t rank = l.strides.size();
  std::vector<Sum> indices(rank);
  if (auto map = op->getAttrOfType<AffineMapAttr>("map")) {
    SmallVector<Attribute> at, results;
    for (Value v : op->getOperands().drop_front(base + 1)) {
      auto constant = v.getDefiningOp<arith::ConstantOp>();
      if (!constant || !isa<IntegerAttr>(constant.getValue()))
        return std::nullopt;
      at.push_back(constant.getValue());
    }
    if (at.size() != map.getValue().getNumInputs() || map.getValue().getNumResults() != rank ||
        failed(map.getValue().constantFold(at, results)))
      return std::nullopt;
    for (auto [index, result] : llvm::zip(indices, results))
      index.constant = cast<IntegerAttr>(result).getInt();
  } else {
    if (op->getNumOperands() < base + 1 + rank)
      return std::nullopt;
    for (size_t d = 0; d < rank; ++d)
      indices[d] = sums.of(op->getOperand(base + 1 + d));
  }
  Sum address;
  auto unknown = [&](int which) {
    Sum leaf;
    leaf.terms.push_back({{view.getAsOpaquePointer(), which}, 1});
    return leaf;
  };
  for (size_t d = 0; d < rank; ++d) {
    if (!ShapedType::isDynamic(l.strides[d]))
      address.add(indices[d], l.strides[d] * l.width);
    else if (!indices[d].terms.empty())
      return std::nullopt;
    else
      address.add(unknown(d), indices[d].constant);
  }
  if (ShapedType::isDynamic(l.offset))
    address.add(unknown(rank), 1);
  else
    address.constant += l.offset * l.width;
  int64_t last = rank ? l.strides.back() : 1;
  if (ShapedType::isDynamic(last))
    return std::nullopt;
  if (last < 0)
    address.constant += (count - 1) * last * l.width;
  return Span{lineOf(l.base, address), address.constant, ((count - 1) * std::abs(last) + 1) * l.width};
}

Span Spans::at(Value view, Value offset, int64_t first, int64_t count, int64_t width) {
  Sum address;
  address.add(sums.of(offset), width);
  return Span{lineOf(byteBase(view), address), address.constant + first * width, count * width};
}

static bool isCommon(const std::optional<BlockGraph::Lanes> &a, const BlockGraph::Lanes &b) {
  return !a || llvm::any_of(llvm::zip(*a, b), [](auto words) { return std::get<0>(words) & std::get<1>(words); });
}

void BlockGraph::Buffer::meet(const Access &a, std::vector<int> &out) const {
  const std::optional<Span> &span = a.span;
  for (const auto &[i, lanes] : parts)
    if (isCommon(a.lanes, lanes))
      out.push_back(i);
  for (int kind = a.writes ? 0 : 1; kind < 2; ++kind) {
    if (!span) {
      out.insert(out.end(), all[kind].begin(), all[kind].end());
      continue;
    }
    out.insert(out.end(), whole[kind].begin(), whole[kind].end());
    for (const auto &[line, per] : lines) {
      const Runs &runs = per[kind];
      auto it = runs.sorted.begin(), end = runs.sorted.end();
      if (line == span->line) {
        it = std::lower_bound(it, end, std::make_tuple(span->start - runs.longest, INT_MIN, INT64_MIN));
        end = std::lower_bound(it, end, std::make_tuple(span->start + span->length, INT_MIN, INT64_MIN));
      }
      for (; it != end; ++it)
        if (line != span->line || std::get<0>(*it) + std::get<2>(*it) > span->start)
          out.push_back(std::get<1>(*it));
    }
  }
}

void BlockGraph::Buffer::add(int i, const Access &a) {
  const auto &[root, span, writes, lanes] = a;
  if (writes && lanes) {
    parts.emplace_back(i, *lanes);
    return;
  }
  all[writes].push_back(i);
  if (!span) {
    whole[writes].push_back(i);
    return;
  }
  Runs &runs = lines[span->line][writes];
  std::tuple<int64_t, int, int64_t> run(span->start, i, span->length);
  runs.sorted.insert(std::upper_bound(runs.sorted.begin(), runs.sorted.end(), run), run);
  runs.longest = std::max(runs.longest, span->length);
}

void BlockGraph::root(int root, const std::vector<int> &others) {
  std::vector<int> &mine = partners[root];
  mine.push_back(root);
  for (int other : others) {
    mine.push_back(other);
    partners[other].push_back(root);
  }
}

void BlockGraph::behind(int i, const std::vector<int> &others) {
  preds.at(i).insert(preds[i].end(), others.begin(), others.end());
}

void BlockGraph::unknown(int i) {
  if (lastUnknown >= 0)
    preds.at(i).push_back(lastUnknown);
  behind(i, since);
  lastUnknown = i;
  since.clear();
  families.clear();
  buffers.clear();
}

void BlockGraph::touch(int i, const std::vector<Use> &uses, const std::vector<Access> &accesses, bool began) {
  if (lastUnknown >= 0)
    preds.at(i).push_back(lastUnknown);
  for (const Use &use : uses) {
    Family &family = families[use.family];
    if (use.key < 0) {
      behind(i, family.every);
      for (auto &[key, resource] : family.keys)
        behind(i, resource.group);
      family.every = {i};
      family.keys.clear();
      continue;
    }
    auto [it, fresh] = family.keys.try_emplace(use.key);
    Resource &resource = it->second;
    if (fresh)
      resource.group = family.every;
    if (resource.mode != use.mode || use.mode == Alone) {
      resource.mode = use.mode;
      resource.before = std::move(resource.group);
      resource.group.clear();
    }
    behind(i, resource.before);
    resource.group.push_back(i);
  }
  if (!began)
    for (const Access &a : accesses)
      for (int root : partners.at(a.root))
        if (auto it = buffers.find(root); it != buffers.end())
          it->second.meet(root == a.root ? a : Access{root, std::nullopt, a.writes, std::nullopt}, preds.at(i));
  for (const Access &a : accesses) {
    if (a.writes && !a.span && !a.lanes && !began) {
      if (a.root == Any)
        buffers.clear();
      buffers[a.root] = Buffer();
    }
    buffers[a.root].add(i, a);
  }
  since.push_back(i);
}

std::vector<std::vector<int>> BlockGraph::take() {
  for (auto [i, behind] : llvm::enumerate(preds)) {
    llvm::sort(behind);
    behind.erase(std::unique(behind.begin(), behind.end()), behind.end());
    if (auto self = llvm::find(behind, (int)i); self != behind.end())
      behind.erase(self);
  }
  return std::move(preds);
}

} // namespace pytorchsim
