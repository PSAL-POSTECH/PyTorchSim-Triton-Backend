// What one op does to one buffer, as MemoryEffectOpInterface states it, and the buffer a view is
// of, as ViewLikeOpInterface states it: the questions the passes in Python ask through _pytorchsim_ext
// so that no pass answers them from an op's name.
#include "PyTorchSim-c/Dialects.h"
#include "PyTorchSim/PyTorchSimOps.h"

#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Support.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/ModRef.h"

using namespace mlir;

/// The PYTORCHSIM_EFFECT_* bit of a read, a write, an allocate or a free.
static int effectBit(const MemoryEffects::EffectInstance &e) {
  MemoryEffects::Effect *k = e.getEffect();
  return isa<MemoryEffects::Read>(k)       ? PYTORCHSIM_EFFECT_READ
         : isa<MemoryEffects::Write>(k)    ? PYTORCHSIM_EFFECT_WRITE
         : isa<MemoryEffects::Allocate>(k) ? PYTORCHSIM_EFFECT_ALLOCATE
                                           : PYTORCHSIM_EFFECT_FREE;
}

/// `effects` as PYTORCHSIM_EFFECT_* bits: one on the transfers in flight (pytorchsim::InFlight) is
/// SYNC, not a read or write of a buffer's data.
static int effectBits(ArrayRef<MemoryEffects::EffectInstance> effects) {
  int got = 0;
  for (const MemoryEffects::EffectInstance &e : effects) {
    if (e.getResource() == pytorchsim::InFlight::get()) {
      got |= PYTORCHSIM_EFFECT_SYNC;
      continue;
    }
    got |= effectBit(e);
  }
  return got;
}

/// The effects `op` states on `v` as PYTORCHSIM_EFFECT_* bits; one on the transfers in flight there
/// (pytorchsim::InFlight) is SYNC, not a read or write of the buffer's data. -1 when `op` states no
/// effects at all, so nothing can be said.
extern "C" int pytorchsimEffectsOn(MlirOperation c_op, MlirValue c_v) {
  Operation *op = unwrap(c_op);
  Value v = unwrap(c_v);
  auto iface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!iface)
    return PYTORCHSIM_EFFECT_UNKNOWN;
  SmallVector<MemoryEffects::EffectInstance> effects;
  iface.getEffectsOnValue(v, effects);
  return effectBits(effects);
}

/// Every effect `op` states, on any value or resource, its regions' included, as
/// PYTORCHSIM_EFFECT_* bits; -1 when it or an op in it states no effects at all.
extern "C" int pytorchsimEffectsOf(MlirOperation c_op) {
  std::optional<SmallVector<MemoryEffects::EffectInstance>> effects =
      getEffectsRecursively(unwrap(c_op));
  return effects ? effectBits(*effects) : PYTORCHSIM_EFFECT_UNKNOWN;
}

/// Whether LLVM states that the intrinsic `call` names accesses no memory. LLVM gives an intrinsic of side
/// effects (IntrHasSideEffects) no memory attribute and one of hidden state inaccessible memory, so neither
/// is one; an operand bundle may add effects of its own.
static bool isIntrinsicWithoutEffects(LLVM::CallIntrinsicOp call) {
  static llvm::LLVMContext context;
  llvm::Intrinsic::ID id = llvm::Intrinsic::lookupIntrinsicID(call.getIntrin());
  return id != llvm::Intrinsic::not_intrinsic && call.getOpBundleSizes().empty() &&
         llvm::Intrinsic::getFnAttributes(context, id).getMemoryEffects().doesNotAccessMemory();
}

/// Whether the inline asm `op` touches memory it does not state. MLIR reads an asm's effects off has_side_effects
/// alone, so one without it states none, whatever its constraints say: that it clobbers memory, or takes an operand by
/// its address. One that takes a pointer may follow it.
static bool isAsmOfUnstatedMemory(LLVM::InlineAsmOp op) {
  StringRef constraints = op.getConstraints();
  return !op.getHasSideEffects() &&
         (constraints.contains("{memory}") || constraints.contains('*') ||
          llvm::any_of(op->getOperandTypes(), [](Type t) { return isa<LLVM::LLVMPointerType>(t); }));
}

/// Each effect `op` itself states, not its regions' ops: how many, the first `cap` of them as a
/// PYTORCHSIM_EFFECT_* bit, the name of the resource (empty for the default one) and the value it is on (null
/// for none). -1 when `op` states nothing. An op that only passes on its regions' effects has none of its own.
extern "C" int pytorchsimEffectsList(MlirOperation c_op, int *modes, MlirStringRef *resources,
                                     MlirValue *values, int cap) {
  Operation *op = unwrap(c_op);
  if (auto code = dyn_cast<LLVM::InlineAsmOp>(op); code && isAsmOfUnstatedMemory(code))
    return PYTORCHSIM_EFFECT_UNKNOWN;
  auto iface = dyn_cast<MemoryEffectOpInterface>(op);
  if (!iface) {
    auto call = dyn_cast<LLVM::CallIntrinsicOp>(op);
    bool none = op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() || (call && isIntrinsicWithoutEffects(call));
    return none ? 0 : PYTORCHSIM_EFFECT_UNKNOWN;
  }
  SmallVector<MemoryEffects::EffectInstance> effects;
  iface.getEffects(effects);
  TypeID unnamed = SideEffects::DefaultResource::getResourceID();
  for (auto [k, e] : llvm::enumerate(effects)) {
    if ((int)k >= cap)
      break;
    modes[k] = effectBit(e);
    resources[k] = wrap(e.getResource()->getResourceID() == unnamed ? StringRef() : e.getResource()->getName());
    values[k] = wrap(e.getValue());
  }
  return effects.size();
}

/// The value `v` is a view of, through every ViewLikeOpInterface whose source is in the same
/// memory space: a cast into another space is another buffer's name, not a view of this one.
extern "C" MlirValue pytorchsimViewRoot(MlirValue c_v) {
  Value v = unwrap(c_v);
  while (auto view = v.getDefiningOp<ViewLikeOpInterface>()) {
    Value src = view.getViewSource();
    auto to = dyn_cast<BaseMemRefType>(v.getType());
    auto from = dyn_cast<BaseMemRefType>(src.getType());
    if (view.getViewDest() != v || !to || !from || to.getMemorySpace() != from.getMemorySpace())
      break;
    v = src;
  }
  return wrap(v);
}

/// Whether `op` is a ViewLikeOpInterface op: its result is a view of its source buffer.
extern "C" bool pytorchsimIsViewLike(MlirOperation c_op) {
  return isa<ViewLikeOpInterface>(unwrap(c_op));
}

/// Whether `op` declares pytorchsim::OpTrait::BankView: its source as one lane's bank.
extern "C" bool pytorchsimIsBankView(MlirOperation c_op) {
  return unwrap(c_op)->hasTrait<pytorchsim::OpTrait::BankView>();
}

/// The result of type `type` among the bank views of `value` that stand in a run right behind the op that makes it;
/// null where that run holds none.
extern "C" MlirValue pytorchsimBankViewBeside(MlirValue c_value, MlirType type) {
  Value value = unwrap(c_value);
  for (Operation *op = value.getDefiningOp()->getNextNode(); op; op = op->getNextNode()) {
    if (!op->hasTrait<pytorchsim::OpTrait::BankView>() || op->getNumOperands() != 1 || op->getOperand(0) != value)
      break;
    if (op->getResult(0).getType() == unwrap(type))
      return wrap(Value(op->getResult(0)));
  }
  return {nullptr};
}

/// Whether `op` declares pytorchsim::OpTrait::RetypedView: a bank read as another element type.
extern "C" bool pytorchsimIsRetypedView(MlirOperation c_op) {
  return unwrap(c_op)->hasTrait<pytorchsim::OpTrait::RetypedView>();
}

/// Whether `op` states no memory effect at all, on any value or resource, its regions' included.
extern "C" bool pytorchsimIsMemoryEffectFree(MlirOperation c_op) {
  return isMemoryEffectFree(unwrap(c_op));
}
