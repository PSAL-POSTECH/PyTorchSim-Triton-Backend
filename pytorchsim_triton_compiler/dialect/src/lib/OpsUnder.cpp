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

ScratchpadLives scratchpadLives(Operation *func, const std::vector<BufferInFlight> &held) {
  ScratchpadLives out;
  auto isLoop = [](Operation *op) {
    return isa<affine::AffineForOp, affine::AffineParallelOp, scf::ForOp, scf::WhileOp, scf::ParallelOp>(op);
  };
  llvm::DenseMap<Operation *, int> at;                   // an op -> its position
  llvm::DenseMap<Operation *, int> last;                 // a loop -> the position of the last op inside it
  llvm::DenseMap<int64_t, SmallVector<Operation *>> numbered; // a loop's number -> the loops that have it
  int count = 0;
  func->walk<WalkOrder::PreOrder>([&](Operation *op) {
    int here = at[op] = count++;
    if (op == func)
      return;
    if (isLoop(op)) {
      last[op] = here;
      if (auto number = op->getAttrOfType<IntegerAttr>("pytorchsim.loop_number"))
        numbered[number.getInt()].push_back(op);
    }
    for (Operation *p = op->getParentOp(); p && p != func; p = p->getParentOp())
      if (isLoop(p))
        last[p] = here;
  });

  std::map<std::string, Operation *> home; // a global -> the one loop whose trip makes it, or null
  std::map<std::string, std::vector<Operation *>> touches;
  func->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op == func)
      return WalkResult::advance();
    if (auto global = dyn_cast<memref::GetGlobalOp>(op)) {
      Operation *loop = nullptr;
      if (auto number = op->getAttrOfType<IntegerAttr>("pytorchsim.made_in_loop"))
        if (auto it = numbered.find(number.getInt()); it != numbered.end() && it->second.size() == 1)
          loop = it->second.front();
      auto [it, fresh] = home.try_emplace(global.getName().str(), loop);
      if (!fresh && it->second != loop)
        it->second = nullptr;
    }
    bool touching = !isa<ViewLikeOpInterface, memref::GetGlobalOp>(op) && !boundsLivesOnly(op);
    auto touch = [&](Value v) {
      if (!inScratchpad(v.getType()))
        return true;
      std::optional<ScratchpadBuffer> buffer = scratchpadBufferOf(v);
      if (!buffer) {
        out.untold = op->getName().getStringRef().str();
        return false;
      }
      if (touching && !buffer->allocated)
        touches[buffer->global].push_back(op);
      return true;
    };
    return llvm::all_of(op->getOperands(), touch) && llvm::all_of(op->getResults(), touch) ? WalkResult::advance()
                                                                                          : WalkResult::interrupt();
  });
  if (!out.untold.empty())
    return out;
  for (const BufferInFlight &b : held) {
    if (b.wait)
      touches[b.global].push_back(b.wait);
    // in flight past the end of its trip: nothing waits for it, or the next trip does
    if (!b.wait || at[b.wait] < at[b.transfer])
      home[b.global] = nullptr;
  }

  for (auto &[global, ops] : touches) {
    Operation *loop = home[global];
    if (loop && !llvm::all_of(ops, [&](Operation *op) { return loop->isProperAncestor(op); }))
      loop = nullptr;
    int from = count, to = -1;
    for (Operation *op : ops) {
      from = std::min(from, at[op]), to = std::max(to, at[op]);
      for (Operation *p = op->getParentOp(); p && p != func && p != loop; p = p->getParentOp())
        if (isLoop(p))
          from = std::min(from, at[p]), to = std::max(to, last[p]);
    }
    out.lives[global] = {from, to};
  }
  for (const BufferInFlight &b : held)
    if (!b.wait)
      out.lives[b.global].second = count - 1;
  return out;
}

} // namespace pytorchsim
