// The walks the passes in Python ask of a whole module or function: only the ops they act on become Python objects.
#include "PyTorchSim/OpsUnder.h"
#include "PyTorchSim-c/Dialects.h"

#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSet.h"

using namespace mlir;

namespace pytorchsim {

constexpr int64_t kScratchpadSpace = 1;

static bool inScratchpad(Type t) {
  auto memref = dyn_cast<MemRefType>(t);
  auto space = memref ? dyn_cast_or_null<IntegerAttr>(memref.getMemorySpace()) : IntegerAttr();
  return space && space.getInt() == kScratchpadSpace;
}

static bool states(Operation *op, Value v, int effect) {
  int got = pytorchsimEffectsOn(wrap(op), wrap(v));
  return got != PYTORCHSIM_EFFECT_UNKNOWN && (got & effect);
}

template <typename Take>
static std::vector<Operation *> collect(Operation *op, Take take) {
  std::vector<Operation *> out;
  op->walk<WalkOrder::PreOrder>([&](Operation *o) {
    if (o != op && take(o))
      out.push_back(o);
  });
  return out;
}

namespace {
/// One pattern of opsNamed.
struct Pattern {
  StringRef head, attribute;
  bool prefix;

  explicit Pattern(StringRef text) : head(text) {
    if (text.ends_with("]") && text.contains('['))
      std::tie(head, attribute) = text.drop_back().split('[');
    prefix = head == "*" || head.ends_with(".*");
    if (prefix)
      head = head.drop_back();
  }
  bool names(StringRef op) const { return prefix ? op.starts_with(head) : op == head; }
};
} // namespace

std::vector<Operation *> opsNamed(Operation *op, const std::vector<std::string> &patterns) {
  std::vector<Pattern> asked(patterns.begin(), patterns.end());
  // A module holds few names and many ops: the patterns that match each name, once.
  llvm::DenseMap<OperationName, SmallVector<const Pattern *, 1>> matching;
  return collect(op, [&](Operation *o) {
    auto [it, fresh] = matching.try_emplace(o->getName());
    if (fresh)
      for (const Pattern &p : asked)
        if (p.names(o->getName().getStringRef()))
          it->second.push_back(&p);
    return llvm::any_of(it->second, [&](const Pattern *p) { return p->attribute.empty() || o->hasAttr(p->attribute); });
  });
}

std::vector<std::string> opNames(Operation *op) {
  llvm::DenseSet<OperationName> seen;
  std::vector<std::string> out;
  op->walk([&](Operation *o) {
    if (o != op && seen.insert(o->getName()).second)
      out.push_back(o->getName().getStringRef().str());
  });
  return out;
}

static bool is(Operation *op, OpKind kind) {
  switch (kind) {
  case OpKind::ViewLike:
    return pytorchsimIsViewLike(wrap(op));
  case OpKind::BankView:
    return pytorchsimIsBankView(wrap(op));
  case OpKind::RetypedView:
    return pytorchsimIsRetypedView(wrap(op));
  case OpKind::TakesMemRef:
    return llvm::any_of(op->getOperandTypes(), [](Type t) { return isa<MemRefType>(t); });
  case OpKind::TakesScratchpad:
    return llvm::any_of(op->getOperandTypes(), inScratchpad);
  case OpKind::BoundsScratchpad:
    return llvm::any_of(op->getResults(), [&](Value v) {
             return inScratchpad(v.getType()) && states(op, v, PYTORCHSIM_EFFECT_ALLOCATE);
           }) ||
           llvm::any_of(op->getOperands(), [&](Value v) {
             return inScratchpad(v.getType()) && states(op, v, PYTORCHSIM_EFFECT_FREE);
           });
  }
  return false;
}

std::vector<Operation *> opsThat(Operation *op, OpKind kind) {
  return collect(op, [&](Operation *o) { return is(o, kind); });
}

std::vector<Operation *> opsUnread(Operation *op, const std::vector<std::string> &keep) {
  llvm::StringSet<> kept;
  for (const std::string &name : keep)
    kept.insert(name);
  return collect(op, [&](Operation *o) {
    bool holds = llvm::any_of(o->getRegions(),
                              [](Region &r) { return llvm::any_of(r, [](Block &b) { return !b.empty(); }); });
    return !holds && o->use_empty() && !kept.contains(o->getName().getStringRef());
  });
}

bool boundsLivesOnly(Operation *op) {
  if (op->getNumRegions())
    return false;
  bool any = false;
  auto bounds = [&](Value v) {
    if (!isa<MemRefType>(v.getType()))
      return true;
    any = true;
    int got = pytorchsimEffectsOn(wrap(op), wrap(v));
    return got == PYTORCHSIM_EFFECT_ALLOCATE || got == PYTORCHSIM_EFFECT_FREE;
  };
  return llvm::all_of(op->getOperands(), bounds) && llvm::all_of(op->getResults(), bounds) && any;
}

bool usesMemRef(Operation *op) {
  auto ranked = [](Type t) { return isa<MemRefType>(t); };
  return llvm::any_of(op->getOperandTypes(), ranked) && llvm::none_of(op->getResultTypes(), ranked);
}

std::optional<ScratchpadBuffer> scratchpadBufferOf(Value v) {
  while (Operation *op = v.getDefiningOp()) {
    if (auto global = dyn_cast<memref::GetGlobalOp>(op))
      return ScratchpadBuffer{global.getName().str(), Value()};
    if (inScratchpad(v.getType()) && states(op, v, PYTORCHSIM_EFFECT_ALLOCATE))
      return ScratchpadBuffer{"", v};
    if (!isa<ViewLikeOpInterface>(op))
      return std::nullopt;
    v = op->getOperand(0);
  }
  return std::nullopt;
}

ScratchpadLives scratchpadLives(Operation *func, const std::vector<std::string> &asked) {
  ScratchpadLives out;
  llvm::StringSet<> wanted;
  for (const std::string &name : asked)
    wanted.insert(name);
  auto isLoop = [](Operation *op) {
    return isa<affine::AffineForOp, affine::AffineParallelOp, scf::ForOp, scf::WhileOp, scf::ParallelOp>(op);
  };
  llvm::DenseMap<Operation *, std::pair<int, int>> loops; // -> its position and that of the last op inside it
  func->walk<WalkOrder::PreOrder>([&](Operation *op) {
    int at = out.ops++;
    if (op == func)
      return;
    if (isLoop(op))
      loops[op] = {at, at};
    for (Operation *p = op->getParentOp(); p && p != func; p = p->getParentOp())
      if (isLoop(p))
        loops[p].second = at;
  });
  int at = 0;
  func->walk<WalkOrder::PreOrder>([&](Operation *op) {
    int here = at++;
    if (op == func)
      return WalkResult::advance();
    auto place = [&] {
      Place got{here, here, here};
      for (Operation *p = op->getParentOp(); p && p != func; p = p->getParentOp())
        if (auto it = loops.find(p); it != loops.end()) {
          got.first = std::min(got.first, it->second.first);
          got.last = std::max(got.last, it->second.second);
        }
      return got;
    };
    bool touches = !isa<ViewLikeOpInterface, memref::GetGlobalOp>(op) && !boundsLivesOnly(op);
    auto touch = [&](Value v) {
      if (!inScratchpad(v.getType()))
        return true;
      std::optional<ScratchpadBuffer> buffer = scratchpadBufferOf(v);
      if (!buffer) {
        out.untold = op->getName().getStringRef().str();
        return false;
      }
      if (!touches || buffer->allocated)
        return true;
      Place p = place();
      auto [it, fresh] = out.lives.try_emplace(buffer->global, p.first, p.last);
      if (!fresh)
        it->second = {std::min(it->second.first, p.first), std::max(it->second.second, p.last)};
      return true;
    };
    if (!llvm::all_of(op->getOperands(), touch) || !llvm::all_of(op->getResults(), touch))
      return WalkResult::interrupt();
    if (wanted.contains(op->getName().getStringRef()))
      out.places.push_back({op, place()});
    return WalkResult::advance();
  });
  return out;
}

} // namespace pytorchsim
