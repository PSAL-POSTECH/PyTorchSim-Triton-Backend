// pytorchsim-read-scratchpad-once: a load of a scratchpad argument at a pointer tile that does not change along some
// dims becomes the load of that tile one element long there, broadcast. Its slot is then read as what it is, and
// anchor-layouts gives the read the tensor's own lanes, whatever lanes the repeated tile is in. An argument of one
// element, which only the first lane holds, is read as a scalar, which every lane gets.
#include "PyTorchSimExt/ScratchpadArguments.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"

namespace mlir {
namespace triton {

#define GEN_PASS_DECL_PYTORCHSIMREADSCRATCHPADONCE
#define GEN_PASS_DEF_PYTORCHSIMREADSCRATCHPADONCE
#include "PyTorchSimExt/Passes.h.inc"

namespace {

using gpu::isConstantAlong, gpu::sourceDim;

RankedTensorType unitAlong(Type t, int d) {
  auto tile = cast<RankedTensorType>(t);
  SmallVector<int64_t> shape(tile.getShape());
  shape[d] = 1;
  return tile.clone(shape);
}

// Tile `v`, which isConstantAlong `d`, one element long there.
Value buildUnitAlong(OpBuilder &b, Value v, int d) {
  RankedTensorType t = unitAlong(v.getType(), d);
  if (t == v.getType())
    return v;
  Operation *def = v.getDefiningOp();
  Location loc = def->getLoc();
  SplatElementsAttr k;
  if (matchPattern(v, m_Constant(&k)))
    return arith::ConstantOp::create(b, loc, t, k.resizeSplat(t));
  if (auto one = dyn_cast<SplatOp>(def))
    return SplatOp::create(b, loc, t, one.getSrc());
  if (auto wide = dyn_cast<BroadcastOp>(def)) {
    Value src = buildUnitAlong(b, wide.getSrc(), d);
    return src.getType() == t ? src : BroadcastOp::create(b, loc, t, src).getResult();
  }
  if (auto unit = dyn_cast<ExpandDimsOp>(def))
    return ExpandDimsOp::create(b, loc, t, buildUnitAlong(b, unit.getSrc(), sourceDim(unit, d)), unit.getAxis());
  if (auto turned = dyn_cast<TransOp>(def))
    return TransOp::create(b, loc, t, buildUnitAlong(b, turned.getSrc(), turned.getOrder()[d]), turned.getOrder());
  SmallVector<Value> operands;
  for (Value o : def->getOperands())
    operands.push_back(isa<RankedTensorType>(o.getType()) ? buildUnitAlong(b, o, d) : o);
  // Attributes that state something per dim of the old tile (tt.contiguity and the like) go with it.
  OperationState state(loc, def->getName(), operands, {t});
  for (NamedAttribute a : def->getAttrs())
    if (!a.getName().getValue().starts_with("tt."))
      state.addAttribute(a.getName(), a.getValue());
  return b.create(state)->getResult(0);
}

// The terms `mask` is the AND of, each of its shape: an AND of fewer dims, broadcast to the tile, is one of them too.
SmallVector<Value> conjunctsOf(OpBuilder &b, Value mask) {
  Operation *def = mask.getDefiningOp();
  if (auto both = dyn_cast_or_null<arith::AndIOp>(def)) {
    SmallVector<Value> terms = conjunctsOf(b, both.getLhs());
    llvm::append_range(terms, conjunctsOf(b, both.getRhs()));
    return terms;
  }
  if (!isa_and_nonnull<BroadcastOp, ExpandDimsOp, TransOp>(def))
    return {mask};
  SmallVector<Value> terms = conjunctsOf(b, def->getOperand(0));
  if (terms.size() == 1)
    return {mask};
  for (Value &term : terms) {
    Operation *moved = b.clone(*def);
    moved->setOperand(0, term);
    term = moved->getResult(0);
  }
  return terms;
}

bool hasOneElement(BlockArgument arg) {
  auto func = cast<FunctionOpInterface>(arg.getOwner()->getParentOp());
  auto sizes = func.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), gpu::kSizesAttr);
  return llvm::all_of(sizes.asArrayRef(), [](int64_t n) { return n == 1; });
}

// The dims `load` reads the same elements along, in increasing order.
SmallVector<int> repeatedDims(LoadOp load) {
  SmallVector<int> dims;
  auto t = cast<RankedTensorType>(load.getType());
  for (int d = 0; d < t.getRank(); ++d)
    if (t.getShape()[d] != 1 && isConstantAlong(load.getPtr(), d))
      dims.push_back(d);
  return dims;
}

void readOnce(LoadOp load) {
  auto t = cast<RankedTensorType>(load.getType());
  if (load.getIsVolatile())
    return;
  OpBuilder b(load);
  Location loc = load.getLoc();
  auto replaceBy = [&](Value wide, bool selects) {
    if (selects)
      wide = arith::SelectOp::create(b, loc, load.getMask(), wide, load.getOther());
    load.getResult().replaceAllUsesWith(wide);
    load.erase();
  };
  BlockArgument arg = gpu::scratchpadArgumentOf(load);
  if (hasOneElement(arg) &&
      llvm::all_of(llvm::seq<int>(0, t.getRank()), [&](int d) { return isConstantAlong(load.getPtr(), d); })) {
    Value one = LoadOp::create(b, loc, arg, load.getCache(), load.getEvict(), /*isVolatile=*/false);
    return replaceBy(SplatOp::create(b, loc, t, one), load.getMask() && load.getOther());
  }
  SmallVector<int> dims = repeatedDims(load);
  if (dims.empty())
    return;
  auto once = [&](Value v) { return llvm::all_of(dims, [&](int d) { return isConstantAlong(v, d); }); };
  // A term of the mask that changes along a repeated dim selects from what was read. One that changes along another dim
  // too bounds the read itself, so the load stays as it is.
  SmallVector<Value> terms, bounds;
  if (load.getMask())
    terms = conjunctsOf(b, load.getMask());
  for (Value term : terms) {
    if (once(term))
      bounds.push_back(term);
    else if (!llvm::all_of(llvm::seq<int>(0, t.getRank()),
                           [&](int d) { return llvm::is_contained(dims, d) || isConstantAlong(term, d); }))
      return;
  }
  bool selects = bounds.size() != terms.size() && load.getOther();
  bool fills = !bounds.empty() && load.getOther() && !selects;
  if (fills && !once(load.getOther()))
    selects = !(fills = false);

  auto unit = [&](Value v) {
    for (int d : dims)
      v = buildUnitAlong(b, v, d);
    return v;
  };
  Value mask;
  for (Value bound : bounds) {
    Value m = unit(bound);
    mask = mask ? arith::AndIOp::create(b, loc, mask, m).getResult() : m;
  }
  Value ptr = unit(load.getPtr()), other = fills ? unit(load.getOther()) : Value();
  Value read = LoadOp::create(b, loc, ptr, mask, other, load.getCache(), load.getEvict(), /*isVolatile=*/false);
  replaceBy(BroadcastOp::create(b, loc, t, read), selects);
}

class PyTorchSimReadScratchpadOncePass
    : public impl::PyTorchSimReadScratchpadOnceBase<PyTorchSimReadScratchpadOncePass> {
public:
  void runOnOperation() override {
    SmallVector<LoadOp> loads;
    getOperation().walk([&](LoadOp load) {
      if (isa<RankedTensorType>(load.getType()) && gpu::scratchpadArgumentOf(load))
        loads.push_back(load);
    });
    for (LoadOp load : loads)
      readOnce(load);
    IRRewriter rewriter(&getContext());
    if (!loads.empty())
      (void)runRegionDCE(rewriter, getOperation()->getRegions());
  }
};

}

}
}
