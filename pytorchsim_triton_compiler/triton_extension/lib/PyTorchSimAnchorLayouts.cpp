// tritongpu-pytorchsim-anchor-layouts: every layout this lane machine fixes, in one place before the one
// remove-layout-conversions: a scratchpad argument's accesses, a dot's and a vcix's operands and result (a dot turned
// where XLA lays its product's rows over the lanes), a reduce's input off its axis, a long scan's input in lane rows, a
// reshape's or cat's result, a tile loaded for dots as they take it.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "PyTorchSim/CrossLaneFolds.h"
#include "PyTorchSim/PyTorchSimDialect.h"
#include "PyTorchSim/PyTorchSimOps.h"
#include "PyTorchSim/PyTorchSimExternDialect.h"
#include "PyTorchSim/PyTorchSimExternOps.h"
#include "PyTorchSimExt/ScratchpadArguments.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LinearLayout.h"
#include <set>

namespace mlir {
namespace triton {
namespace gpu {

#define GEN_PASS_DECL_TRITONGPUPYTORCHSIMANCHORLAYOUTS
#define GEN_PASS_DECL_TRITONGPUPYTORCHSIMSTRIPPINS
#define GEN_PASS_DEF_TRITONGPUPYTORCHSIMANCHORLAYOUTS
#define GEN_PASS_DEF_TRITONGPUPYTORCHSIMSTRIPPINS
#include "PyTorchSimExt/Passes.h.inc"

namespace {

Attribute blocked(MLIRContext *ctx, ArrayRef<unsigned> spt, unsigned axis, unsigned lanes) {
  unsigned rank = spt.size();
  SmallVector<unsigned> tpw(rank, 1), wpc(rank, 1), order;
  tpw[axis] = lanes;
  order.push_back(axis);
  for (int d = rank - 1; d >= 0; --d)
    if (unsigned(d) != axis)
      order.push_back(d);
  return BlockedEncodingAttr::get(ctx, spt, tpw, wpc, order,
                                  CGAEncodingAttr::get1CTALayout(ctx, rank));
}

Attribute laneLayout(MLIRContext *ctx, unsigned rank, unsigned axis, unsigned lanes) {
  return blocked(ctx, SmallVector<unsigned>(rank, 1), axis, lanes);
}

Attribute bankLayout(MLIRContext *ctx, ArrayRef<int64_t> shape, unsigned axis, unsigned lanes) {
  SmallVector<unsigned> spt(shape.begin(), shape.end());
  return blocked(ctx, spt, axis, lanes);
}

SmallVector<int> laneDims(RankedTensorType t) {
  SmallVector<int> out;
  LinearLayout ll = toLinearLayout(t);
  auto kLane = StringAttr::get(t.getContext(), "lane");
  if (!llvm::is_contained(ll.getInDimNames(), kLane))
    return out;
  for (int p = 0; p < ll.getInDimSizeLog2(kLane); ++p)
    for (auto [d, v] : llvm::enumerate(ll.getBasis(kLane, p)))
      if (v && t.getShape()[d] != 1 && !llvm::is_contained(out, int(d)))
        out.push_back(d);
  return out;
}

Value convertTo(OpBuilder &b, Location loc, Value v, Attribute enc) {
  auto t = cast<RankedTensorType>(v.getType());
  if (t.getEncoding() == enc)
    return v;
  return ConvertLayoutOp::create(b, loc, t.cloneWithEncoding(enc), v);
}

// `v` kept in `enc`: a pytorchsim_extern.layout_constraint, which remove-layout-conversions propagates from
// (it is a LayoutAnchor) and strip-pins removes.
Value pin(OpBuilder &b, Location loc, Value v, Attribute enc) {
  Value in = convertTo(b, loc, v, enc);
  return ::pytorchsim::external::LayoutConstraintOp::create(b, loc, in.getType(), in, enc).getResult();
}

void retypeResult(Operation *op, unsigned i, Type want) {
  Value r = op->getResult(i);
  Type old = r.getType();
  if (old == want)
    return;
  r.setType(want);
  if (r.use_empty())
    return;
  OpBuilder b(op->getContext());
  b.setInsertionPointAfter(op);
  auto back = ConvertLayoutOp::create(b, op->getLoc(), old, r);
  r.replaceAllUsesExcept(back, back);
}

Attribute laneLayoutOf(RankedTensorType t, unsigned axis, unsigned lanes) {
  MLIRContext *ctx = t.getContext();
  Attribute enc = laneLayout(ctx, t.getRank(), axis, lanes);
  LinearLayout ll = toLinearLayout(t.getShape(), enc);
  auto bases = ll.getBases();
  auto &regs = bases[StringAttr::get(ctx, "register")];
  std::stable_partition(regs.begin(), regs.end(),
                        [&](const std::vector<int32_t> &b) { return b[axis] < int32_t(lanes); });
  return LinearEncodingAttr::get(ctx, LinearLayout(std::move(bases), ll.getOutDims(),
                                                   ll.isSurjective()));
}

bool isZeroSplat(Value v) {
  while (auto cvt = v.getDefiningOp<ConvertLayoutOp>())
    v = cvt.getSrc();
  if (auto splat = v.getDefiningOp<SplatOp>())
    v = splat.getSrc();
  Attribute value;
  if (!matchPattern(v, m_Constant(&value)))
    return false;
  if (auto dense = dyn_cast<SplatElementsAttr>(value))
    value = dense.getSplatValue<Attribute>();
  if (auto f = dyn_cast<FloatAttr>(value))
    return f.getValue().isZero();
  if (auto i = dyn_cast<IntegerAttr>(value))
    return i.getValue().isZero();
  return false;
}

int minorDim(Value v, int axis, unsigned lanes, Attribute &slot, int &kept);

// Whether `v`, a dot's operand with K its dimension `k`, has K on the lanes through layout conversions: a B that is a
// tt.trans of a rank-2 tile, or one computed element by element from a scratchpad argument whose slot has it there, by
// its widest load (minorDim). The matrix unit takes such weights transposed, as they lie.
bool isTransposedTile(Value v, int k, unsigned lanes) {
  while (auto cvt = v.getDefiningOp<ConvertLayoutOp>())
    v = cvt.getSrc();
  auto type = cast<RankedTensorType>(v.getType());
  if (type.getRank() != 2)
    return false;
  if (v.getDefiningOp<TransOp>())
    return k == 0;
  Attribute slot;
  int kept;
  minorDim(v, k, lanes, slot, kept);
  return slot && laneDims(type.cloneWithEncoding(slot)) == SmallVector<int>{k};
}

// The array takes A with K on the lanes, B and the product with N. A turned dot is computed as C^T = B^T A^T, the array's
// A its B and every operand's last axis but one on the lanes, the rows the reduce keeps there. The array's B, when a
// transposed tile, keeps K on the lanes, as it lies; the target's lowering pushes it so.
void anchorDot(DotOp dot, unsigned lanes, bool turned) {
  OpBuilder b(dot);
  Location loc = dot.getLoc();
  auto ct = cast<RankedTensorType>(dot.getC().getType());
  unsigned batch = ct.getRank() - 2, axis = turned ? batch : batch + 1;
  auto over = [&](Value v, unsigned d) {
    return convertTo(b, loc, v, laneLayoutOf(cast<RankedTensorType>(v.getType()), d, lanes));
  };
  auto laid = [&](Value v) { return over(v, axis); };
  Value a = turned && isTransposedTile(dot.getA(), 1, lanes) ? over(dot.getA(), 1) : laid(dot.getA());
  Value bv = !turned && isTransposedTile(dot.getB(), 0, lanes) ? over(dot.getB(), 0) : laid(dot.getB());

  Value c;
  if (isZeroSplat(dot.getC())) {
    auto t = ct.cloneWithEncoding(laneLayoutOf(ct, axis, lanes));
    Type elt = t.getElementType();
    Value zero = arith::ConstantOp::create(b, loc, elt, cast<TypedAttr>(b.getZeroAttr(elt)));
    Value empty = tensor::EmptyOp::create(b, loc, t, ValueRange{});
    c = linalg::FillOp::create(b, loc, ValueRange{zero}, ValueRange{empty}).result();
  } else {
    c = laid(dot.getC());
  }
  ArrayAttr maps;
  if (turned) {
    // The array's m walks the dot's N and its n the dot's M: B is [k, m], A [n, k], C [n, m], after the batch's axes.
    auto dim = [&](unsigned d) { return b.getAffineDimExpr(d); };
    AffineExpr m = dim(batch), n = dim(batch + 1), k = dim(batch + 2);
    auto map = [&](AffineExpr row, AffineExpr col) {
      SmallVector<AffineExpr> at = llvm::map_to_vector(llvm::seq(batch), dim);
      at.append({row, col});
      return AffineMap::get(batch + 3, 0, at, b.getContext());
    };
    maps = b.getAffineMapArrayAttr({map(k, m), map(n, k), map(n, m)});
    std::swap(a, bv);
  }
  auto product = ::pytorchsim::DotOp::create(b, loc, c.getType(), a, bv, c, Value(), maps);
  auto back = ConvertLayoutOp::create(b, loc, dot.getType(), product.getResult());
  dot.replaceAllUsesWith(back.getResult());
  dot.erase();
}

// The one axis every dot `load` reaches wants on the lanes, in the load's own axes: through elementwise ops of its
// shape, conversions, rank-2 transposes and the values a loop or a branch carries. None where no dot is reached or
// two of them differ.
std::optional<int> axisDotsWant(LoadOp load) {
  auto shape = cast<RankedTensorType>(load.getType()).getShape();
  int last = shape.size() - 1;
  std::optional<int> axis;
  bool clash = false;
  SmallVector<std::pair<Value, int>> todo{{load.getResult(), 0}};
  DenseSet<std::pair<Value, int>> seen;
  auto visit = [&](Value x, int turned) {
    auto t = dyn_cast<RankedTensorType>(x.getType());
    SmallVector<int64_t> want(shape);
    if (turned)
      std::reverse(want.begin(), want.end());
    if (t && t.getShape() == ArrayRef<int64_t>(want) && seen.insert({x, turned}).second)
      todo.push_back({x, turned});
  };
  while (!todo.empty() && !clash) {
    auto [x, turned] = todo.pop_back_val();
    for (OpOperand &use : x.getUses()) {
      Operation *user = use.getOwner();
      if (isa<::pytorchsim::DotOp>(user)) {
        SmallVector<int> on = laneDims(cast<RankedTensorType>(x.getType()));
        if (on.size() != 1)
          continue;
        int at = turned ? last - on.front() : on.front();
        clash |= axis && *axis != at;
        axis = at;
      } else if (auto loop = dyn_cast<scf::ForOp>(user)) {
        if (use.getOperandNumber() >= loop.getNumControlOperands()) {
          visit(loop.getTiedLoopRegionIterArg(&use), turned);
          visit(loop.getTiedLoopResult(&use), turned);
        }
      } else if (isa<scf::YieldOp>(user)) {
        Operation *parent = user->getParentOp();
        if (isa<scf::ForOp, scf::IfOp>(parent))
          visit(parent->getResult(use.getOperandNumber()), turned);
        if (auto loop = dyn_cast<scf::ForOp>(parent))
          visit(loop.getRegionIterArg(use.getOperandNumber()), turned);
      } else if (auto trans = dyn_cast<TransOp>(user)) {
        if (last == 1)
          visit(trans.getResult(), !turned);
      } else if (user->hasTrait<OpTrait::Elementwise>() || isa<ConvertLayoutOp>(user)) {
        for (Value r : user->getResults())
          visit(r, turned);
      }
    }
  }
  return clash ? std::nullopt : axis;
}

// A tile is loaded in the layout the dots it reaches want: a DMA writes a tile in any layout at one cost, so what
// stands between the load and the dot -- a select, a loop that carries the tile to its next trip -- is laid the
// same and nothing moves across the lanes. No DMA loads a scratchpad argument, whose layout is the tensor's
// (anchorScratchpadAccess).
void anchorLoad(LoadOp load, unsigned lanes) {
  auto old = dyn_cast<RankedTensorType>(load.getType());
  if (!old || old.getRank() < 2 || load->use_empty() || scratchpadArgumentOf(load))
    return;
  std::optional<int> axis = axisDotsWant(load);
  if (!axis)
    return;
  Attribute enc = laneLayoutOf(old, *axis, lanes);
  OpBuilder b(load);
  for (OpOperand &o : load->getOpOperands())
    if (isa<RankedTensorType>(o.get().getType()))
      o.set(convertTo(b, load.getLoc(), o.get(), enc));
  load.getResult().setType(old.cloneWithEncoding(enc));
  b.setInsertionPointAfter(load);
  Value held = pin(b, load.getLoc(), load.getResult(), enc);
  Value back = convertTo(b, load.getLoc(), held, old.getEncoding());
  load.getResult().replaceUsesWithIf(back, [&](OpOperand &o) { return !held.getDefiningOp()->isAncestor(o.getOwner()); });
}

// The values `v` is one of: what a loop carries into it or an scf.if yields; none for any other value.
SmallVector<Value> carriedInto(Value v) {
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg == loop.getInductionVar())
      return {};
    return {loop.getTiedLoopInit(arg)->get(), loop.getTiedLoopYieldedValue(arg)->get()};
  }
  auto res = cast<OpResult>(v);
  if (auto loop = dyn_cast<scf::ForOp>(res.getOwner()))
    return carriedInto(loop.getTiedLoopRegionIterArg(res));
  if (auto branch = dyn_cast<scf::IfOp>(res.getOwner()))
    return {branch.thenYield().getOperand(res.getResultNumber()), branch.elseYield().getOperand(res.getResultNumber())};
  return {};
}

// The layout an anchor already fixed for v: that of the product of a pytorchsim.dot or of a tile loaded for one
// (anchorLoad) that reaches v through elementwise ops of v's shape, loops and branches, when exactly one such layout
// does. With `reshapes`, through a tt.reshape too, in the layout the reshape carries the product's to. `seen`: the
// values already looked at.
Attribute anchoredLayout(Value v, bool reshapes, DenseSet<Value> &seen) {
  auto shape = cast<RankedTensorType>(v.getType()).getShape();
  Attribute found;
  bool clash = false;
  SmallVector<Value> work{v};
  while (!work.empty() && !clash) {
    Value x = work.pop_back_val();
    if (!seen.insert(x).second)
      continue;
    SmallVector<Value> carried = carriedInto(x);
    work.append(carried);
    Operation *def = x.getDefiningOp();
    if (!def || !carried.empty())
      continue;
    if (auto cvt = dyn_cast<ConvertLayoutOp>(def)) {
      auto held = cvt.getSrc().getDefiningOp<::pytorchsim::external::LayoutConstraintOp>();
      if (cvt.getSrc().getDefiningOp<::pytorchsim::DotOp>() || (held && held.getSrc().getDefiningOp<LoadOp>())) {
        Attribute enc = cvt.getSrc().getType().getEncoding();
        clash = found && found != enc;
        found = enc;
      } else {
        work.push_back(cvt.getSrc());
      }
      continue;
    }
    if (auto view = dyn_cast<ReshapeOp>(def); view && reshapes && !view.getAllowReorder()) {
      Attribute src = anchoredLayout(view.getSrc(), reshapes, seen), enc;
      auto *infer = src ? dyn_cast<DialectInferLayoutInterface>(&src.getDialect()) : nullptr;
      if (!infer || failed(infer->inferReshapeOpEncoding(view.getSrc().getType().getShape(), src, shape, enc,
                                                         /*allowReorder=*/false, std::nullopt)))
        continue;
      clash = found && found != enc;
      found = enc;
      continue;
    }
    if (!def->hasTrait<OpTrait::Elementwise>())
      continue;
    for (Value o : def->getOperands())
      if (auto ot = dyn_cast<RankedTensorType>(o.getType()); ot && ot.getShape() == shape)
        work.push_back(o);
  }
  return clash ? Attribute() : found;
}

Attribute anchoredLayout(Value v, bool reshapes = false) {
  DenseSet<Value> seen;
  return anchoredLayout(v, reshapes, seen);
}

// A reduce whose input an anchor laid along the reduced axis, on lanes, over more elements than
// there are lanes, reduces in two steps: first the elements each lane holds of the axis, in that
// anchored layout, then only the [.., lanes, ..] partial in the layout anchorReduce gives it. Both
// the first step's input and its split view are pinned, so the second step's layout does not move
// back over them. `onLanes`, when given, is the layout to split in instead of an anchor's, and
// splits a reduce whose other dims are all 1 too.
void splitLaneReduce(ReduceOp red, unsigned lanes, Attribute onLanes = {}) {
  auto t = cast<RankedTensorType>(red.getOperand(0).getType());
  int rank = t.getRank(), axis = red.getAxis();
  auto shape = t.getShape();
  int64_t n = shape[axis];
  if (rank < 2 || n <= lanes || n % lanes ||
      (!onLanes &&
       llvm::none_of(llvm::seq(rank), [&](int d) { return d != axis && shape[d] != 1; })))
    return;
  Attribute inLane = onLanes ? onLanes : anchoredLayout(red.getOperand(0));
  if (!inLane || !llvm::is_contained(laneDims(t.cloneWithEncoding(inLane)), axis))
    return;
  Location loc = red.getLoc();
  SmallVector<int64_t> split(shape.begin(), shape.end());
  split[axis] = n / lanes;
  split.insert(split.begin() + axis + 1, lanes);
  auto *infer = dyn_cast<DialectInferLayoutInterface>(&inLane.getDialect());
  Attribute splitEnc;
  if (!infer || failed(infer->inferReshapeOpEncoding(shape, inLane, split, splitEnc,
                                                     /*allowReorder=*/false, loc)))
    return;
  OpBuilder b(red);
  SmallVector<Value> parts;
  for (Value v : red.getOperands()) {
    auto vt = cast<RankedTensorType>(v.getType());
    Value whole = pin(b, loc, v, inLane);
    Value r = ReshapeOp::create(b, loc, RankedTensorType::get(split, vt.getElementType(), splitEnc),
                                whole, /*allowReorder=*/false);
    parts.push_back(pin(b, loc, r, splitEnc));
  }
  auto first = ReduceOp::create(b, loc, parts, axis);
  IRMapping map;
  red.getCombineOp().cloneInto(&first.getCombineOp(), map);
  for (unsigned i = 0; i < red->getNumOperands(); ++i)
    red->setOperand(i, first->getResult(i));
}

// The layout v is made in, under the conversions between its maker and its reader.
Attribute madeLayout(Value v) {
  while (auto c = v.getDefiningOp<ConvertLayoutOp>())
    v = c.getSrc();
  return cast<RankedTensorType>(v.getType()).getEncoding();
}

// The reduces the lanes fold: one operand, combined by one combiner of the element and the accumulator that
// the target's cross-lane unit folds over that element type (pytorchsim::foldOf).
bool foldsAcrossLanes(ReduceOp red, const ::pytorchsim::CrossLaneFolds &unit) {
  if (red.getNumOperands() != 1)
    return false;
  Block &body = red.getCombineOp().front();
  if (body.getOperations().size() != 2)
    return false;
  Operation &comb = body.front();
  Type elem = cast<RankedTensorType>(red.getOperand(0).getType()).getElementType();
  if (!::pytorchsim::foldOf(unit, &comb, elem))
    return false;
  return llvm::is_contained(comb.getOperands(), body.getArgument(0)) &&
         llvm::is_contained(comb.getOperands(), body.getArgument(1));
}

// Whether the result of `red` goes as it is into a scratchpad argument, where a fold across the lanes lands it. Any
// other axis no longer than the lanes, which crosses them with nothing of it reduced first, leaves them to a DRAM
// tile's rows (minorDim's `kept`): the DMA lays those at no more cost.
bool foldsIntoArgument(ReduceOp red) {
  SmallVector<Value> todo(red->getResults());
  DenseSet<Value> seen(todo.begin(), todo.end());
  while (!todo.empty())
    for (Operation *user : todo.pop_back_val().getUsers()) {
      if (scratchpadArgumentOf(user))
        return true;
      if (user->hasTrait<OpTrait::Elementwise>() || isa<ConvertLayoutOp, ExpandDimsOp, ReshapeOp>(user))
        for (Value r : user->getResults())
          if (seen.insert(r).second)
            todo.push_back(r);
    }
  return false;
}

// The layout that lays a reduce's axis across the lanes: the axis's lanes first, then each lane's
// rows, its wraps of the axis outermost -- a lane holds its rows of every lap.
Attribute axisOnLanes(MLIRContext *ctx, int rank, int axis, unsigned lanes) {
  SmallVector<unsigned> tpw(rank, 1), wpc(rank, 1), order;
  tpw[axis] = lanes;
  for (int d = rank - 1; d >= 0; --d)
    if (d != axis)
      order.push_back(d);
  order.push_back(axis);
  return BlockedEncodingAttr::get(ctx, SmallVector<unsigned>(rank, 1), tpw, wpc, order,
                                  CGAEncodingAttr::get1CTALayout(ctx, rank));
}

// ONLY AN ADDRESS: whether `v` reaches a load's pointer, through tensor ops (a load or store's own
// result does not carry it on).
bool reachesLoadAddress(Value v) {
  SmallVector<Value> todo{v};
  DenseSet<Value> seen{v};
  while (!todo.empty()) {
    Value w = todo.pop_back_val();
    for (Operation *user : w.getUsers()) {
      if (auto load = dyn_cast<LoadOp>(user); load && load.getPtr() == w)
        return true;
      if (isa<LoadOp, StoreOp>(user))
        continue;
      for (Value r : user->getResults())
        if (isa<RankedTensorType>(r.getType()) && seen.insert(r).second)
          todo.push_back(r);
    }
  }
  return false;
}

// THE ROWS ONE LANE HOLDS, when an address in the kernel reads a row through `row // K`: K
// consecutive rows read one row of that operand, so holding them in one lane keeps the
// operand's broadcast in that lane's registers -- held by rows across the lanes, the operand
// has to be spread over the lanes after it is loaded. All of a lane's rows, `extent / lanes`,
// when that is a multiple of every such K; 1, the rows across the lanes, otherwise.
unsigned rowsPerLane(Operation *root, int dim, int64_t extent, unsigned lanes) {
  if (extent % lanes != 0)
    return 1;
  int64_t held = extent / lanes;
  bool found = false;
  bool fits = true;
  root->walk([&](arith::DivSIOp div) {
    auto t = dyn_cast<RankedTensorType>(div.getType());
    if (!t || t.getRank() <= dim || t.getShape()[dim] != extent)
      return;
    for (auto [d, n] : llvm::enumerate(t.getShape()))
      if (int(d) != dim && n != 1)
        return;
    APInt k;
    if (!matchPattern(div.getRhs(), m_ConstantInt(&k)) || k.getSExtValue() <= 1)
      return;
    if (!reachesLoadAddress(div.getResult()))
      return;
    found = true;
    fits &= held % k.getSExtValue() == 0;
  });
  return found && fits ? unsigned(held) : 1u;
}

// AN ADDRESS THAT SPLITS A KEPT DIM AT A STRIDE NO POWER OF TWO (`x // 7168`, `x % 24`), the dim as long as
// `t`'s and every other dim 1: materialize-layouts carries such a load as a gathering DMA along that dim,
// and refuses it once the dim is cut into digits (DigitRefused) -- which holding the reduced axis
// outermost does to a dim a lane holds more of than there are lanes (DeepSeek-V3's MoE routing, 65536 x 8
// over rows of 7168; Qwen3.5's 8192 x 32 over rows of 24). A power-of-two stride keeps the dim whole
// in the digits' bits (Qwen3-30B's combine, rows of 2048).
bool splitsKeptDimOffPowerOfTwo(Operation *root, RankedTensorType t, int axis) {
  bool found = false;
  root->walk([&](Operation *op) {
    if (found || !isa<arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(op))
      return;
    auto rt = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!rt || rt.getRank() != t.getRank())
      return;
    int dim = -1;
    for (auto [d, n] : llvm::enumerate(rt.getShape()))
      if (n != 1) {
        if (dim >= 0)
          return;
        dim = int(d);
      }
    if (dim < 0 || dim == axis || rt.getShape()[dim] != t.getShape()[dim])
      return;
    APInt k;
    if (!matchPattern(op->getOperand(1), m_ConstantInt(&k)) || k.getSExtValue() <= 1 || k.isPowerOf2())
      return;
    found = reachesLoadAddress(op->getResult(0));
  });
  return found;
}

// Whether the scalar `x` is known a multiple of `n`: a product by one, or a loop's counter from and by such constants.
bool isMultipleOf(Value x, int64_t n) {
  auto divides = [&](Value v) {
    APInt k;
    return matchPattern(v, m_ConstantInt(&k)) && k.getSExtValue() % n == 0;
  };
  if (auto product = x.getDefiningOp<arith::MulIOp>())
    return divides(product.getLhs()) || divides(product.getRhs());
  auto arg = dyn_cast<BlockArgument>(x);
  auto loop = arg ? dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()) : scf::ForOp();
  return divides(x) || (loop && x == loop.getInductionVar() && divides(loop.getLowerBound()) && divides(loop.getStep()));
}

// Whether `x`, an index tile, is a block's range from a multiple of `n`, its length: a remainder or a quotient by a
// multiple or a power-of-two divisor of it takes the range's bits apart, none carried.
bool isAlignedBlock(Value x, int64_t n) {
  auto made = [](Value v) {
    while (Operation *def = v.getDefiningOp()) {
      if (!isa<ConvertLayoutOp, ExpandDimsOp, BroadcastOp, arith::ExtSIOp, arith::ExtUIOp>(def))
        break;
      v = def->getOperand(0);
    }
    return v;
  };
  auto isRange = [&](Value v) {
    auto range = made(v).getDefiningOp<MakeRangeOp>();
    return range && range.getStart() == 0 && range.getEnd() == n;
  };
  if (isRange(x))
    return true;
  auto sum = made(x).getDefiningOp<arith::AddIOp>();
  for (int c : {0, 1})
    if (auto start = sum ? made(sum->getOperand(c)).getDefiningOp<SplatOp>() : SplatOp())
      if (isRange(sum->getOperand(1 - c)) && isMultipleOf(start.getSrc(), n))
        return true;
  return false;
}

// The elements `v`, an index or a pointer tile, moves by from index 0 of its dim `d` to `at`, a power of two; none where
// it is no sum or difference of ranges times constants, or takes the quotient or the remainder of one whose bits may
// carry (tt.contiguity, isAlignedBlock). `wraps`, where given, takes any other remainder as the steps between its wraps,
// and is set to its divisor times what it is multiplied by.
std::optional<int64_t> strideOf(Value v, int d, int64_t at = 1, int64_t *wraps = nullptr) {
  Operation *def = v.getDefiningOp();
  auto t = dyn_cast<RankedTensorType>(v.getType());
  if (!def || !t)
    return std::nullopt;
  if (t.getShape()[d] == 1 || isa<SplatOp>(def) || matchPattern(v, m_Constant()))
    return 0;
  if (isa<MakeRangeOp>(def))
    return at;
  if (isa<ConvertLayoutOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(def) || isSameStepCast(def))
    return strideOf(def->getOperand(0), d, at, wraps);
  if (auto wide = dyn_cast<BroadcastOp>(def))
    return strideOf(wide.getSrc(), d, at, wraps);
  if (auto unit = dyn_cast<ExpandDimsOp>(def))
    return strideOf(unit.getSrc(), d - (d > int(unit.getAxis())), at, wraps);
  if (isa<arith::AddIOp, AddPtrOp>(def)) {
    auto a = strideOf(def->getOperand(0), d, at, wraps), b = strideOf(def->getOperand(1), d, at, wraps);
    return a && b ? std::optional<int64_t>(*a + *b) : std::nullopt;
  }
  if (isa<arith::SubIOp>(def)) {
    auto a = strideOf(def->getOperand(0), d, at, wraps), b = strideOf(def->getOperand(1), d, at, wraps);
    return a && b ? std::optional<int64_t>(*a - *b) : std::nullopt;
  }
  if (isa<arith::RemSIOp, arith::RemUIOp>(def)) {
    auto runs = def->getAttrOfType<DenseIntElementsAttr>("tt.contiguity");
    if (runs && runs.getNumElements() == t.getRank() && runs.getValues<APInt>()[d].getSExtValue() >= t.getShape()[d])
      return strideOf(def->getOperand(0), d, at, wraps);
    DenseElementsAttr by;
    if (matchPattern(def->getOperand(1), m_Constant(&by)) && by.isSplat() &&
        by.getSplatValue<APInt>().getSExtValue() % t.getShape()[d] == 0 &&
        isAlignedBlock(def->getOperand(0), t.getShape()[d]))
      return strideOf(def->getOperand(0), d, at, wraps);
  }
  if (isa<arith::RemSIOp, arith::RemUIOp>(def) && wraps && !*wraps) {
    Value by = def->getOperand(1);
    while (auto cvt = by.getDefiningOp<ConvertLayoutOp>())
      by = cvt.getSrc();
    DenseElementsAttr k;
    if (matchPattern(by, m_Constant(&k)) && k.isSplat()) {
      auto x = strideOf(def->getOperand(0), d, at, wraps);
      *wraps = k.getSplatValue<APInt>().getSExtValue();
      return x;
    }
  }
  if (isa<arith::RemSIOp, arith::RemUIOp, arith::DivSIOp, arith::DivUIOp>(def)) {
    int64_t n = t.getShape()[d];
    DenseElementsAttr by;
    auto x = strideOf(def->getOperand(0), d, at, wraps);
    if (!x || !matchPattern(def->getOperand(1), m_Constant(&by)) || !by.isSplat())
      return std::nullopt;
    int64_t k = by.getSplatValue<APInt>().getSExtValue();
    if (*x == 0)
      return 0;
    if (*x != at || !llvm::isPowerOf2_64(k) || !isAlignedBlock(def->getOperand(0), n))
      return std::nullopt;
    return isa<arith::RemSIOp, arith::RemUIOp>(def) ? at % k : at / k;
  }
  if (isa<arith::MulIOp>(def))
    for (int c : {0, 1}) {
      Value by = def->getOperand(c);
      while (auto cvt = by.getDefiningOp<ConvertLayoutOp>())
        by = cvt.getSrc();
      DenseElementsAttr k;
      if (!matchPattern(by, m_Constant(&k)) || !k.isSplat())
        continue;
      if (auto x = strideOf(def->getOperand(1 - c), d, at, wraps)) {
        int64_t times = k.getSplatValue<APInt>().getSExtValue();
        if (wraps)
          *wraps *= times;
        return *x * times;
      }
    }
  return std::nullopt;
}

// Whether `v` reaches, through elementwise ops and conversions, an op that `reads` holds for.
bool reaches(Value v, llvm::function_ref<bool(Operation *)> reads) {
  SmallVector<Value> worklist{v};
  DenseSet<Value> seen{v};
  while (!worklist.empty())
    for (Operation *user : worklist.pop_back_val().getUsers()) {
      if (reads(user))
        return true;
      if (user->hasTrait<OpTrait::Elementwise>() ||
          isa<ConvertLayoutOp, ExpandDimsOp, ::pytorchsim::external::LayoutConstraintOp>(user))
        for (Value result : user->getResults())
          if (seen.insert(result).second)
            worklist.push_back(result);
    }
  return false;
}

// The two dimensions of a value that a dot's rows and columns are, or none of it (-1).
struct RowsAndColumns {
  Value v;
  int row, col;
  bool asMade = true;
};

// `at` one op on, at the results of its user `op`: through an elementwise op, a layout conversion, a tt.trans, a dot that
// adds its product to it, and a loop that yields it. Null where `op` is none of them; no longer `asMade` past an op that
// computes.
RowsAndColumns through(RowsAndColumns at, OpOperand &use) {
  Operation *op = use.getOwner();
  if (auto loop = isa<scf::YieldOp>(op) ? dyn_cast<scf::ForOp>(op->getParentOp()) : scf::ForOp())
    return {loop.getResult(use.getOperandNumber()), at.row, at.col, at.asMade};
  if (auto trans = dyn_cast<TransOp>(op)) {
    auto to = [&](int d) { return d < 0 ? d : int(llvm::find(trans.getOrder(), d) - trans.getOrder().begin()); };
    return {trans.getResult(), to(at.row), to(at.col), at.asMade};
  }
  if (auto dot = dyn_cast<DotOp>(op); dot && use.getOperandNumber() == 2)
    return {dot.getResult(), at.row, at.col, false};
  if (op->getNumResults() == 1 && (op->hasTrait<OpTrait::Elementwise>() || isa<ConvertLayoutOp>(op)))
    return {op->getResult(0), at.row, at.col, at.asMade && isa<ConvertLayoutOp, arith::TruncFOp, arith::ExtFOp>(op)};
  return {};
}

// The dimension of a reshape's result that is dimension `d` of its source, whole; -1 where none is.
int keptBy(ReshapeOp view, int d) {
  auto in = view.getSrc().getType().getShape(), out = view.getType().getShape();
  auto before = [](ArrayRef<int64_t> shape, int d) { return computeProduct(shape.take_front(d)); };
  for (int k = 0, rank = out.size(); k < rank; ++k)
    if (in[d] != 1 && out[k] == in[d] && before(out, k) == before(in, d))
      return k;
  return -1;
}

// A dimension of a tensor as a kernel walks it: `size` steps of `step` elements in memory, 0 where unknown.
struct Steps {
  int64_t size, step;
};

// How a kernel of the graph walks a kernel argument's tensor (kernel_spec.Arg.readers): its loops, and those it folds; or
// the step of the dimension it takes over the lanes whatever the graph has, else 0.
struct TensorReader {
  SmallVector<Steps> loops, reduced;
  int64_t lanes = 0;
};

SmallVector<TensorReader> readersOf(BlockArgument arg) {
  SmallVector<TensorReader> readers;
  auto func = arg ? dyn_cast<FunctionOpInterface>(arg.getOwner()->getParentOp()) : FunctionOpInterface();
  auto stated = func ? func.getArgAttrOfType<ArrayAttr>(arg.getArgNumber(), kReadersAttr) : ArrayAttr();
  auto steps = [](Attribute flat) {
    SmallVector<Steps> out;
    for (ArrayRef<int64_t> at = cast<DenseI64ArrayAttr>(flat).asArrayRef(); at.size() > 1; at = at.drop_front(2))
      out.push_back({at[0], at[1]});
    return out;
  };
  for (Attribute reader : stated ? stated.getValue() : ArrayRef<Attribute>()) {
    ArrayRef<Attribute> parts = cast<ArrayAttr>(reader).getValue();
    readers.push_back({steps(parts[0]), steps(parts[1]),
                       parts.size() > 2 ? cast<DenseI64ArrayAttr>(parts[2]).asArrayRef().front() : 0});
  }
  return readers;
}

// The words a lane holds of a register.
constexpr int64_t kSublanes = 8;

// The lanes and sublanes a `over` x `in` matrix fills with `over` along the lanes, in whole registers.
int64_t paddedSize(int64_t over, int64_t in, unsigned lanes) {
  return llvm::divideCeil(over, lanes) * llvm::divideCeil(in, kSublanes);
}

// A dot's product in memory, its rows, columns and readers, and whether those read it `asMade`, with no op in between: XLA
// then makes a reshape of it part of the dot, whose columns are those of a head.
struct WholeMatrix {
  Steps row, col;
  SmallVector<TensorReader> readers;
  bool asMade = true;
  std::optional<bool> rowsForDot{};     // whether a dot of the kernel takes the rows over the lanes, where one reads it

  // The columns that `reader` steps over at once where it takes them apart, 0 where it does not.
  int64_t part(const TensorReader &reader) const {
    int64_t least = 0;
    for (const Steps &loop : llvm::concat<const Steps>(reader.loops, reader.reduced))
      if (col.step && loop.step > col.step && loop.step < col.size * col.step && loop.step % col.step == 0 &&
          loop.step != row.step && (!least || loop.step / col.step < least))
        least = loop.step / col.step;
    return least;
  }

  void splitColumns() {
    for (const TensorReader &reader : readers)
      if (int64_t columns = asMade ? part(reader) : 0)
        col.size = columns;
  }

  // What the readers ask, counted as XLA does (LeftDimReductions): below 0 the rows over the lanes, else the columns. A
  // fold asks for the dimension it leaves, a reshape that takes one of the two apart for the other, a slice for the
  // smaller of its two padded sizes.
  int64_t asked(unsigned lanes) const {
    int64_t sum = 0;
    for (const TensorReader &reader : readers) {
      auto along = [&](ArrayRef<Steps> loops, Steps dim) {
        for (const Steps &loop : loops)
          if (dim.step && (loop.step == dim.step || (loop.step < dim.step && loop.size * loop.step >= dim.size * dim.step)))
            return std::min(loop.size, dim.size);
        return int64_t(0);
      };
      int64_t foldsRow = along(reader.reduced, row), foldsCol = along(reader.reduced, col);
      int64_t rows = foldsRow ? foldsRow : along(reader.loops, row), cols = foldsCol ? foldsCol : along(reader.loops, col);
      if (part(reader))
        cols = 0;
      if (rows && cols) {
        int64_t byRows = paddedSize(rows, cols, lanes), byCols = paddedSize(cols, rows, lanes);
        if ((rows < row.size || cols < col.size) && byRows != byCols)
          sum += byRows < byCols ? -100 : 100;
        else
          sum += (foldsRow ? 1 : 0) - (foldsCol ? 1 : 0);
      } else if (rows) {
        sum -= rows >= int64_t(lanes) ? 100 : 0;
      } else if (cols) {
        sum += cols >= int64_t(lanes) ? 100 : 0;
      }
    }
    return sum;
  }
};

// Whether XLA lays the rows of `whole` over the lanes, by GetConvolutionOutputLayout's steps after a LayoutConstraint's
// and a fixed-layout reader's (TensorReader::lanes, a dot of the kernel): the one that pads it less, then the columns
// where they are more, then what its readers ask, `inKernel` among them.
bool rowsOverLanes(WholeMatrix whole, int64_t inKernel, unsigned lanes) {
  for (const TensorReader &reader : whole.readers)
    if (reader.lanes && (reader.lanes == whole.row.step || reader.lanes == whole.col.step))
      return reader.lanes == whole.row.step;
  if (whole.rowsForDot)
    return *whole.rowsForDot;
  whole.splitColumns();
  int64_t rows = whole.row.size, columns = whole.col.size;
  int64_t byRows = paddedSize(rows, columns, lanes), byColumns = paddedSize(columns, rows, lanes);
  if (byRows != byColumns)
    return byRows < byColumns;
  return columns <= rows && whole.asked(lanes) + inKernel < 0;
}

// The dimension of the tensor at `ptr` that dimension `d` of its tile walks, whole: as many of the tile's steps as the
// tensor's dimension they run in has, up to a longer step of the tile (a tensor stated flat). The tile's `size` where the
// kernel argument states no such dimension.
Steps wholeSteps(Value ptr, int d, int64_t size) {
  BlockArgument arg = argumentOf(ptr);
  auto func = arg ? dyn_cast<FunctionOpInterface>(arg.getOwner()->getParentOp()) : FunctionOpInterface();
  std::optional<int64_t> step = strideOf(ptr, d);
  Steps whole{size, step ? std::abs(*step) : 0};
  if (!func || !whole.step)
    return whole;
  auto sizes = func.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), kSizesAttr);
  auto strides = func.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), kStridesAttr);
  int64_t end = 0;
  if (sizes && strides)
    for (auto [n, stride] : llvm::zip(sizes.asArrayRef(), strides.asArrayRef()))
      if (stride > 0 && whole.step % stride == 0 && whole.step < n * stride && (!end || n * stride < end))
        end = n * stride;
  for (int k = 0, rank = cast<RankedTensorType>(ptr.getType()).getRank(); end && k < rank; ++k)
    if (std::optional<int64_t> other = k == d ? std::nullopt : strideOf(ptr, k); other && std::abs(*other) > whole.step)
      end = std::min(end, std::abs(*other));
  whole.size = end ? end / whole.step : size;
  return whole;
}

// The load `v`, a tile, is of, and which of its dimensions is `v`'s `d`: through layout conversions, transposes and
// elementwise ops, whose first operand that leads to one it is.
std::pair<LoadOp, int> loadOf(Value v, int d) {
  Operation *def = v.getDefiningOp();
  if (auto load = dyn_cast_or_null<LoadOp>(def))
    return {load, d};
  if (auto trans = dyn_cast_or_null<TransOp>(def))
    return loadOf(trans.getSrc(), trans.getOrder()[d]);
  if (def && (def->hasTrait<OpTrait::Elementwise>() ||
              isa<ConvertLayoutOp, ::pytorchsim::external::LayoutConstraintOp>(def)))
    for (Value o : def->getOperands())
      if (auto t = dyn_cast<RankedTensorType>(o.getType()); t && t.getRank() == cast<RankedTensorType>(v.getType()).getRank())
        if (auto found = loadOf(o, d); found.first)
          return found;
  return {LoadOp(), d};
}

Steps wholeSteps(Value v, int d) {
  int64_t size = cast<RankedTensorType>(v.getType()).getShape()[d];
  auto [load, at] = loadOf(v, d);
  return load ? wholeSteps(load.getPtr(), at, size) : Steps{size, 0};
}

// The dots known to be turned or not.
using TurnedDots = DenseMap<Operation *, bool>;
bool isTurned(DotOp dot, unsigned lanes, TurnedDots &turned);

// What the readers of a dot's product in the kernel ask, as WholeMatrix::asked counts; where one stores it, its place in
// memory and the readers of that tensor go to `whole`, and where a dot reads it, the dimension that lays over the
// lanes: unless its folds, a row of lanes each, move more across them than the product turned for the dot does.
int64_t askedInKernel(RowsAndColumns product, WholeMatrix &whole, unsigned lanes, TurnedDots &turned) {
  int64_t asked = 0, rowFolds = 0, colFolds = 0;
  std::optional<bool> rowsForDot;
  SmallVector<RowsAndColumns> todo{product};
  DenseSet<Value> seen;
  while (!todo.empty()) {
    RowsAndColumns at = todo.pop_back_val();
    if (!seen.insert(at.v).second)
      continue;
    auto shape = cast<RankedTensorType>(at.v.getType()).getShape();
    for (OpOperand &use : at.v.getUses()) {
      if (auto red = dyn_cast<ReduceOp>(use.getOwner())) {
        rowFolds += int(red.getAxis()) == at.row;
        colFolds += int(red.getAxis()) == at.col;
      } else if (auto view = dyn_cast<ReshapeOp>(use.getOwner())) {
        int row = keptBy(view, at.row), col = keptBy(view, at.col);
        if (row >= 0 && col >= 0)
          todo.push_back({view.getResult(), row, col, at.asMade});
        else if (row >= 0 && shape[at.row] >= int64_t(lanes))
          asked -= 100;
        else if (col >= 0 && shape[at.col] >= int64_t(lanes))
          asked += 100;
      } else if (auto store = dyn_cast<StoreOp>(use.getOwner()); store && store.getValue() == at.v) {
        whole.row.step = wholeSteps(store.getPtr(), at.row, 0).step;
        whole.col.step = wholeSteps(store.getPtr(), at.col, 0).step;
        whole.readers.append(readersOf(argumentOf(store.getPtr())));
        whole.asMade &= at.asMade;
      } else if (auto dot = dyn_cast<DotOp>(use.getOwner()); dot && use.getOperandNumber() < 2) {
        // anchorDot's: a turned dot's operands with their last axis but one over the lanes, any other's with their last.
        rowsForDot = at.row == int(shape.size()) - (isTurned(dot, lanes, turned) ? 2 : 1);
      } else if (RowsAndColumns next = through(at, use); next.v) {
        todo.push_back(next);
      }
    }
  }
  auto made = cast<RankedTensorType>(product.v.getType()).getShape();
  if (rowsForDot && (*rowsForDot ? made[product.row] > rowFolds * lanes : made[product.col] > colFolds * lanes))
    whole.rowsForDot = rowsForDot;
  return asked + rowFolds - colFolds;
}

// Whether a dot adds its product to nothing but products: to zeros, or to what a loop carries that starts as them.
bool addsToZero(Value c) {
  if (auto arg = dyn_cast<BlockArgument>(c))
    if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()); loop && arg != loop.getInductionVar())
      return addsToZero(loop.getTiedLoopInit(arg)->get());
  return isZeroSplat(c);
}

// The step in memory of the dimension over the lanes of a scratchpad argument; none for any other.
std::optional<int64_t> laneStepOf(BlockArgument arg) {
  auto func = arg ? dyn_cast<FunctionOpInterface>(arg.getOwner()->getParentOp()) : FunctionOpInterface();
  auto lanes = func ? func.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), kLaneDimensionAttr) : DenseI64ArrayAttr();
  return lanes ? std::optional<int64_t>(lanes[1]) : std::nullopt;
}

// Whether a layout_constraint that the product `at` comes to, or the scratchpad argument that alone takes it, has its
// rows over the lanes; none where it comes to none. A reshape before it may take the rows or the columns apart (a
// convolution's strips and image rows): the lanes then hold the one left whole, or the other.
std::optional<bool> statedRowsOverLanes(RowsAndColumns at) {
  while (at.v && at.v.hasOneUse() && (at.row >= 0 || at.col >= 0)) {
    OpOperand &use = *at.v.use_begin();
    if (auto stated = dyn_cast<::pytorchsim::external::LayoutConstraintOp>(use.getOwner())) {
      SmallVector<int> lanes = laneDims(cast<RankedTensorType>(stated.getResult().getType()));
      return at.row >= 0 ? lanes == SmallVector<int>{at.row} : lanes != SmallVector<int>{at.col};
    }
    if (auto store = dyn_cast<StoreOp>(use.getOwner())) {
      std::optional<int64_t> lanes = laneStepOf(scratchpadArgumentOf(store));
      auto on = [&](int d) { return d >= 0 && lanes && strideOf(store.getPtr(), d) == lanes; };
      return on(at.row) || on(at.col) || (lanes && at.row >= 0) ? std::optional<bool>(on(at.row)) : std::nullopt;
    }
    auto view = dyn_cast<ReshapeOp>(use.getOwner());
    auto to = [&](int d) { return d < 0 ? d : keptBy(view, d); };
    at = view ? RowsAndColumns{view.getResult(), to(at.row), to(at.col), at.asMade} : through(at, use);
  }
  return std::nullopt;
}

// Whether XLA lays the rows of a dot over the lanes, and it is turned around for it: as a layout_constraint its product
// comes to says, else by the whole product's rows and columns and its readers (rowsOverLanes); an 8-bit one's columns
// where those leave it open. A dot that reads the product is decided first; one a loop brings back to itself is not
// turned for it.
bool isTurned(DotOp dot, unsigned lanes, TurnedDots &turned) {
  auto [known, first] = turned.insert({dot, false});
  if (!first)
    return known->second;
  int row = cast<RankedTensorType>(dot.getC().getType()).getRank() - 2, col = row + 1;
  RowsAndColumns product{dot.getResult(), row, col, addsToZero(dot.getC())};
  WholeMatrix whole{{wholeSteps(dot.getA(), row).size, 0}, {wholeSteps(dot.getB(), col).size, 0}, {}};
  int64_t asked = askedInKernel(product, whole, lanes, turned);
  if (getElementTypeOrSelf(dot.getA().getType()).getIntOrFloatBitWidth() == 8)
    whole.readers.clear(), asked = 0;
  std::optional<bool> stated = statedRowsOverLanes(product);
  return turned[dot] = stated ? *stated : rowsOverLanes(whole, asked, lanes);
}

// Whether XLA had the tensor a reduce over `axis` reads with its dimension `row` over the lanes, as a dot's product: by its
// readers in the graph where the kernel argument states them, else by those in the kernel.
bool readRowsOverLanes(Value tile, int row, int axis, unsigned lanes) {
  WholeMatrix whole{wholeSteps(tile, row), wholeSteps(tile, axis), {}};
  if (LoadOp load = loadOf(tile, axis).first)
    whole.readers = readersOf(argumentOf(load.getPtr()));
  WholeMatrix unread;
  TurnedDots turned;
  int64_t inKernel = whole.readers.empty() ? askedInKernel({tile, row, axis}, unread, lanes, turned) : 0;
  return rowsOverLanes(whole, inKernel, lanes);
}

// The dimension of a scratchpad argument over the lanes (contract.scratchpad.ScratchpadLayout): `columns` long, `step`
// elements a step in memory, and the rows that lie together, `innerRows` a run and `innerStep` rows apart in memory, of
// `elements` in all; elementOf numbers element `k` in the slot's order, a row of columns after another.
struct LaneDimension {
  int64_t columns, step, innerRows, innerStep, elements;
  int64_t rowOf(int64_t k) const { return k / (columns * step) * step + k % (columns * step) % step; }
  int64_t elementOf(int64_t k) const {
    int64_t row = rowOf(k), run = innerRows * innerStep;
    row = (row / run * innerStep + row % innerStep) * innerRows + row % run / innerStep;
    return row * columns + k % (columns * step) / step;
  }
  // Whether a dimension of rows, `from` elements a step, has left its own rows at `to`, where no other dimension of the
  // tile steps (`alone`): a run that the slot holds in another order than memory ends in between.
  bool leavesItsRows(int64_t from, int64_t to, bool alone) const {
    auto leaves = [&](int64_t run) { return rowOf(from) % run && rowOf(to) >= run && (!alone || rowOf(to) % run); };
    return innerStep > 1 && elementOf(from) % columns == 0 && (leaves(innerStep) || leaves(innerStep * innerRows));
  }
};

LaneDimension laneDimensionOf(BlockArgument arg) {
  auto func = cast<FunctionOpInterface>(arg.getOwner()->getParentOp());
  auto ints = [&](StringRef name) {
    return func.getArgAttrOfType<DenseI64ArrayAttr>(arg.getArgNumber(), name).asArrayRef();
  };
  auto at = ints(kLaneDimensionAttr);
  return {at[0], at[1], at[2], at[3], llvm::product_of(ints(kSizesAttr))};
}

// The layout a tile of type `t` at `ptr` has in a scratchpad argument with `over` on the lanes: the bits that step under a
// lane count of columns over the lanes; among a lane's registers what repeats an element (step 0), its rows (axes whose
// steps do not nest each together), then its lane rounds, on past the tensor's end, and a row's parts side by side, a
// repeat that fills no register last where the rows do; then an axis's bits past its rows or columns, masked out, a
// column's on lanes the slot leaves free, those past a run of rows beside the axis's others, and the one dimension whose
// place an index gives. One that steps an element and wraps at the lanes' count goes on over them, around
// (lower-scratchpad-accesses). Null where it is no view.
Attribute scratchpadLayoutOf(RankedTensorType t, Value ptr, LaneDimension over, unsigned lanes) {
  int64_t columns = over.columns;
  MLIRContext *ctx = t.getContext();
  int rank = t.getRank();
  LinearLayout ll = toLinearLayout(t.getShape(), laneLayout(ctx, rank, 0, lanes));
  auto bases = ll.getBases();
  auto &lane = bases[StringAttr::get(ctx, "lane")];
  lane.assign(lane.size(), {std::vector<int32_t>(rank, 0)});
  SmallVector<std::pair<int64_t, std::vector<int32_t>>> rows, rounds, repeats;
  std::set<int> laneDim, partDim;
  bool banked = columns == 1;
  struct Bit {
    int64_t at;
    bool leavesItsRows, pastItsRows;
    int64_t columnPast;
    std::vector<int32_t> base;
  };
  SmallVector<Bit> bits;
  SmallVector<std::vector<int32_t>> past, indexed;
  auto stepsAlone = [&](int d, int64_t step, int64_t to) {
    return llvm::none_of(llvm::seq(rank), [&](int other) {
      int64_t size = t.getShape()[other], first = other == d || size == 1 ? 0 : strideOf(ptr, other).value_or(0);
      return first > step && to % first == 0 && to / first < size && llvm::isPowerOf2_64(to / first);
    });
  };
  for (int d = 0; d < rank; ++d) {
    int64_t n = t.getShape()[d], within = 0;
    if (n == 1)
      continue;
    std::optional<int64_t> step = strideOf(ptr, d);
    if (int64_t wraps = 0; !step && over.step == 1 && columns % lanes == 0 && n <= int64_t(lanes) &&
                           strideOf(ptr, d, 1, &wraps) == 1 && wraps == int64_t(lanes)) {
      for (int64_t bit = 1; bit < n; bit *= 2) {
        bits.push_back({bit, false, false, 0, std::vector<int32_t>(rank, 0)});
        bits.back().base[d] = bit;
      }
      continue;
    }
    if (!llvm::isPowerOf2_64(n) || (step ? *step < 0 : !indexed.empty()))
      return {};
    for (int64_t bit = 1; !step && bit < n; bit *= 2) {
      indexed.emplace_back(rank, 0);
      indexed.back()[d] = bit;
    }
    if (!step)
      continue;
    for (int64_t bit = 1; bit < n; bit *= 2) {
      std::optional<int64_t> moved = strideOf(ptr, d, bit);
      if (!moved || *moved < 0)
        return {};
      int64_t run = *step % over.step ? over.step : columns * over.step;
      bool past = *step % run != 0 && *moved >= run;
      bool leaves = bit > 1 && over.leavesItsRows(*step, *moved, stepsAlone(d, *step, *moved));
      within = leaves ? within : over.elementOf(*moved);
      bits.push_back({within, leaves, past, past && *step % over.step == 0 ? *moved / over.step : 0,
                      std::vector<int32_t>(rank, 0)});
      bits.back().base[d] = bit;
    }
  }
  llvm::stable_sort(bits, [](auto &a, auto &b) { return a.pastItsRows < b.pastItsRows; });
  std::set<int64_t> walked;
  auto isFreeLane = [&](int64_t at) {
    return at < int64_t(lanes) && llvm::isPowerOf2_64(at) &&
           llvm::all_of(lane[llvm::Log2_64(at)], [](int32_t x) { return x == 0; });
  };
  for (auto &[at, leavesItsRows, pastItsRows, columnPast, base] : bits) {
    bool outside = columnPast && (columnPast % columns || at >= over.elements);
    if (leavesItsRows) {
      rows.push_back({at, base});
    } else if (outside && columnPast % lanes == 0) {
      rounds.push_back({columnPast, base});
    } else if (outside || (!walked.insert(at).second && pastItsRows)) {
      if (columnPast && isFreeLane(columnPast)) {
        lane[llvm::Log2_64(columnPast)] = base;
        laneDim.insert(llvm::find_if(base, [](int32_t x) { return x != 0; }) - base.begin());
      } else {
        past.push_back(base);
      }
    } else if (at == 0) {
      repeats.push_back({at, base});
    } else if (at % columns == 0) {
      rows.push_back({at, base});
    } else if (at > columns) {
      return {};
    } else if (at % lanes == 0) {
      rounds.push_back({at, base});
    } else if (isFreeLane(at)) {
      lane[llvm::Log2_64(at)] = base;
      laneDim.insert(llvm::find_if(base, [](int32_t x) { return x != 0; }) - base.begin());
      banked = true;
    } else {
      rounds.push_back({at, base});
      partDim.insert(llvm::find_if(base, [](int32_t x) { return x != 0; }) - base.begin());
    }
  }
  if (!banked || llvm::any_of(partDim, [&](int d) { return laneDim.count(d); }))
    return {};
  auto steps = [](auto &a, auto &b) { return a.first < b.first; };
  auto inAxisOrder = [&](auto &held) {
    auto axis = [](const std::vector<int32_t> &base) {
      return llvm::find_if(base, [](int32_t x) { return x != 0; }) - base.begin();
    };
    llvm::stable_sort(held, steps);
    bool nests = true;
    for (size_t i = 1; i < held.size(); ++i)
      nests &= axis(held[i].second) == axis(held[i - 1].second) || held[i].first >= 2 * held[i - 1].first;
    if (nests)
      return;
    SmallVector<int64_t> first(rank, -1);
    for (auto &[at, base] : held)
      if (first[axis(base)] < 0)
        first[axis(base)] = at;
    llvm::stable_sort(held, [&](auto &a, auto &b) {
      return std::pair(first[axis(a.second)], axis(a.second)) < std::pair(first[axis(b.second)], axis(b.second));
    });
  };
  inAxisOrder(rows);
  inAxisOrder(rounds);
  auto &regs = bases[StringAttr::get(ctx, "register")];
  regs.clear();
  int64_t whole = kSublanes * 32 / t.getElementTypeBitWidth();
  bool outside = (int64_t(1) << repeats.size()) < whole && (int64_t(1) << rows.size()) >= whole;
  SmallVector<decltype(&rows)> order{&rows, &rounds};
  order.insert(outside ? order.end() : order.begin(), &repeats);
  for (auto *held : order)
    for (auto &[at, base] : *held)
      regs.push_back(base);
  regs.insert(regs.end(), past.begin(), past.end());
  regs.insert(regs.end(), indexed.begin(), indexed.end());
  return LinearEncodingAttr::get(ctx, LinearLayout(std::move(bases), ll.getOutDims(), /*requireSurjective=*/true));
}

// The load or store `op` of a tile of type `t` in the layout `enc`, its value, address and mask converted from and to it.
void accessIn(Operation *op, RankedTensorType t, Attribute enc) {
  OpBuilder b(op);
  for (OpOperand &o : op->getOpOperands())
    if (isa<RankedTensorType>(o.get().getType()))
      o.set(convertTo(b, op->getLoc(), o.get(), enc));
  if (isa<LoadOp>(op))
    retypeResult(op, 0, t.cloneWithEncoding(enc));
}

// The mask of a load, without what of it varies along the dims `repeated` only; none where it varies along those and
// others at once. `shape` is the mask's, `enc` its layout.
FailureOr<Value> maskWithout(OpBuilder &b, Location loc, Value mask, const std::set<int> &repeated,
                             ArrayRef<int64_t> shape, Attribute enc) {
  Value kept;
  SmallVector<Value> todo{mask};
  while (!todo.empty()) {
    Value v = todo.pop_back_val();
    auto t = cast<RankedTensorType>(v.getType());
    bool along = false, across = false;
    for (auto [d, n] : llvm::enumerate(t.getShape()))
      (repeated.count(d) ? along : across) |= n != 1;
    if (along && !across)
      continue;
    if (along) {
      Operation *def = v.getDefiningOp();
      if (!isa_and_nonnull<arith::AndIOp, BroadcastOp, ConvertLayoutOp>(def))
        return failure();
      todo.append(def->operand_begin(), def->operand_end());
      continue;
    }
    if (t.getShape() != shape)
      v = BroadcastOp::create(b, loc, RankedTensorType::get(shape, t.getElementType(), t.getEncoding()), v);
    v = convertTo(b, loc, v, enc);
    kept = kept ? arith::AndIOp::create(b, loc, kept, v).getResult() : v;
  }
  return kept;
}

// `load`, of an address repeated along some dims of its tile, as a load of each element once and a broadcast of those:
// a slot's layout then holds for what is there, and the tile takes that of the ops that read it, as XLA's does.
LoadOp loadOnce(LoadOp load) {
  auto wide = load.getPtr().getDefiningOp<BroadcastOp>();
  if (!wide || load.getOther())
    return load;
  auto from = cast<RankedTensorType>(wide.getSrc().getType()), to = cast<RankedTensorType>(load.getType());
  std::set<int> repeated;
  for (int d = 0, rank = to.getRank(); d < rank; ++d)
    if (from.getShape()[d] != to.getShape()[d])
      repeated.insert(d);
  OpBuilder b(load);
  Value mask = load.getMask();
  if (mask) {
    FailureOr<Value> once = maskWithout(b, load.getLoc(), mask, repeated, from.getShape(), from.getEncoding());
    if (failed(once))
      return load;
    mask = *once;
  }
  auto narrow = cast<LoadOp>(b.clone(*load));
  narrow.getPtrMutable().assign(wide.getSrc());
  narrow.getMaskMutable().clear();
  if (mask)
    narrow.getMaskMutable().assign(mask);
  narrow.getResult().setType(RankedTensorType::get(from.getShape(), to.getElementType(), from.getEncoding()));
  load.replaceAllUsesWith(BroadcastOp::create(b, load.getLoc(), to, narrow.getResult()).getResult());
  load.erase();
  return narrow;
}

// The accesses of a scratchpad argument in the layout the tensor has there, the values they load and store converted
// from and to it: remove-layout-conversions takes them for anchors. One of no such layout stays as it is, and
// tts-to-pytorchsim refuses it by name.
void anchorScratchpadAccess(Operation *op, unsigned lanes) {
  BlockArgument arg = scratchpadArgumentOf(op);
  auto load = dyn_cast<LoadOp>(op);
  Value ptr = arg ? op->getOperand(0) : Value();
  auto t = dyn_cast_or_null<RankedTensorType>(!arg ? Type() : load ? load.getType() : cast<StoreOp>(op).getValue().getType());
  if (Attribute enc = t ? scratchpadLayoutOf(t, ptr, laneDimensionOf(arg), lanes) : Attribute())
    accessIn(op, t, enc);
}

// A store to DRAM in XLA's layout of the tensor there: over the lanes the dim its address steps by least, of those that
// fill the most lanes. A DMA takes any, so remove-layout-conversions takes it for a seed.
void layOutDramStore(StoreOp store, unsigned lanes) {
  auto t = dyn_cast<RankedTensorType>(store.getValue().getType());
  if (!t || scratchpadArgumentOf(store))
    return;
  int minor = -1;
  std::pair<int64_t, int64_t> best;
  for (int d = 0, rank = t.getRank(); d < rank; ++d) {
    std::optional<int64_t> step = strideOf(store.getPtr(), d);
    if (!step)
      return;
    std::pair<int64_t, int64_t> cost{-std::min<int64_t>(t.getShape()[d], lanes), std::abs(*step)};
    if (*step == 0 || t.getShape()[d] == 1 || (minor >= 0 && cost >= best))
      continue;
    minor = d;
    best = cost;
  }
  if (minor >= 0)
    accessIn(store, t, axisOnLanes(store.getContext(), t.getRank(), minor, lanes));
}

// The layout a load of a scratchpad argument gives `v` through reshapes, transposes and elementwise ops; null where none
// does.
Attribute slotLayoutOf(Value v) {
  Operation *def = v.getDefiningOp();
  if (auto load = dyn_cast_or_null<LoadOp>(def))
    return scratchpadArgumentOf(load) ? cast<RankedTensorType>(v.getType()).getEncoding() : Attribute();
  if (isa_and_nonnull<ReshapeOp, TransOp>(def)) {
    auto from = cast<RankedTensorType>(def->getOperand(0).getType()), to = cast<RankedTensorType>(v.getType());
    Attribute src = slotLayoutOf(def->getOperand(0)), enc;
    auto *infer = src ? dyn_cast<DialectInferLayoutInterface>(&src.getDialect()) : nullptr;
    auto view = dyn_cast<ReshapeOp>(def);
    if (!infer || (view && view.getAllowReorder()) ||
        failed(view ? infer->inferReshapeOpEncoding(from.getShape(), src, to.getShape(), enc, /*allowReorder=*/false,
                                                    std::nullopt)
                    : infer->inferTransOpEncoding(src, from.getShape(), cast<TransOp>(def).getOrder(), enc, std::nullopt)))
      return {};
    return enc;
  }
  if (def && (def->hasTrait<OpTrait::Elementwise>() || isa<ConvertLayoutOp>(def)))
    for (Value o : def->getOperands())
      if (Attribute enc = isa<RankedTensorType>(o.getType()) ? slotLayoutOf(o) : Attribute())
        return enc;
  return {};
}

// XLA's lane dimension of a reduce's operand: the dim of lanes / 4 or more that its widest load, through elementwise ops
// and loops, steps by least, or has over the lanes in a slot, also behind a reshape or a transpose (slotLayoutOf); -1 where
// no load says or a dot made it. `slot`: that load's layout in a scratchpad argument.
// `kept`: the like dim of `lanes` or more but `axis` of a load from DRAM; -1 where a layout_constraint lays `axis` there or
// a load repeats each of its rows in turn, which the DMA lays over the lanes only in pieces.
int minorDim(Value v, int axis, unsigned lanes, Attribute &slot, int &kept) {
  auto shape = cast<RankedTensorType>(v.getType()).getShape();
  int minor = -1;
  bool stated = false, repeats = false;
  int64_t widest = 0;
  SmallVector<Value> todo{v};
  DenseSet<Value> seen{v};
  auto follow = [&](Value o) {
    auto t = dyn_cast<RankedTensorType>(o.getType());
    if (t && t.getRank() == int64_t(shape.size()) && seen.insert(o).second)
      todo.push_back(o);
  };
  while (!todo.empty()) {
    Value made = todo.pop_back_val();
    Operation *def = made.getDefiningOp();
    auto arg = dyn_cast<BlockArgument>(made);
    if (auto loop = dyn_cast_or_null<scf::ForOp>(arg ? arg.getOwner()->getParentOp() : def)) {
      unsigned i = arg ? arg.getArgNumber() - loop.getNumInductionVars() : cast<OpResult>(made).getResultNumber();
      follow(loop.getInitArgs()[i]);
      follow(loop.getYieldedValues()[i]);
      continue;
    }
    if (!def)
      continue;
    if (isa<DotOp, ::pytorchsim::DotOp>(def))
      return -1;
    if (auto load = dyn_cast<LoadOp>(def)) {
      int64_t width = 1;
      SmallVector<std::pair<int64_t, int>> steps;
      bool known = true;
      for (int d = 0, rank = shape.size(); d < rank && known; ++d) {
        auto s = strideOf(load.getPtr(), d);
        known = s.has_value();
        if (known && *s != 0) {
          width *= shape[d];
          steps.push_back({std::abs(*s), d});
        }
        repeats |= known && *s == 0 && strideOf(load.getPtr(), d, shape[d] / 2).value_or(0) != 0;
      }
      if (!known || width <= widest)
        continue;
      widest = width;
      llvm::sort(steps);
      auto at = llvm::find_if(steps, [&](auto &s) { return shape[s.second] * 4 >= int64_t(lanes); });
      minor = at == steps.end() ? -1 : at->second;
      auto t = cast<RankedTensorType>(load.getType());
      bool inSlot = bool(scratchpadArgumentOf(load));
      slot = inSlot && t.getShape() == shape ? t.getEncoding() : Attribute();
      if (SmallVector<int> on = inSlot && t.getRank() == int64_t(shape.size()) ? laneDims(t) : SmallVector<int>();
          on.size() == 1 && shape[on[0]] * 4 >= int64_t(lanes))
        minor = on[0];
      auto row = llvm::find_if(steps, [&](auto &s) { return s.second != axis && shape[s.second] >= int64_t(lanes); });
      kept = inSlot || row == steps.end() ? -1 : row->second;
      continue;
    }
    if (isa<ReshapeOp, TransOp>(def)) {
      auto t = cast<RankedTensorType>(made.getType());
      Attribute held = slotLayoutOf(made);
      SmallVector<int> on = held ? laneDims(t.cloneWithEncoding(held)) : SmallVector<int>();
      if (on.size() == 1 && shape[on[0]] * 4 >= int64_t(lanes) && t.getNumElements() > widest) {
        widest = t.getNumElements();
        minor = on[0];
        slot = {};
        kept = -1;
      }
      continue;
    }
    if (isa<::pytorchsim::external::LayoutConstraintOp>(def))
      stated |= laneDims(cast<RankedTensorType>(made.getType())) == SmallVector<int>{axis};
    if (def->hasTrait<OpTrait::Elementwise>() ||
        isa<ConvertLayoutOp, BroadcastOp, ::pytorchsim::external::LayoutConstraintOp>(def))
      llvm::for_each(def->getOperands(), follow);
  }
  if (stated || repeats)
    kept = -1;
  return minor;
}

// XLA's lane dimension of a value a dot reads too: the dim the dots that read `v`, or a value elementwise ops join it to,
// lay over the lanes. The dots state their operands' layouts, elementwise ops pass them on, and a reduce states none, so
// it takes the one there. -1 where no dot reads it, or two read it apart.
int dotLaneDim(Value v) {
  auto shape = cast<RankedTensorType>(v.getType()).getShape();
  int lane = -1;
  SmallVector<Value> todo{v};
  DenseSet<Value> seen{v};
  auto joins = [](Operation *op) { return op && (op->hasTrait<OpTrait::Elementwise>() || isa<ConvertLayoutOp>(op)); };
  auto follow = [&](Value o) {
    auto t = dyn_cast<RankedTensorType>(o.getType());
    if (t && t.getShape() == shape && seen.insert(o).second)
      todo.push_back(o);
  };
  while (!todo.empty()) {
    Value x = todo.pop_back_val();
    for (Operation *user : x.getUsers()) {
      if (auto dot = dyn_cast<::pytorchsim::DotOp>(user); dot && llvm::is_contained(dot->getOperands().take_front(2), x)) {
        SmallVector<int> at = laneDims(cast<RankedTensorType>(x.getType()));
        if (at.size() != 1 || (lane >= 0 && lane != at[0]))
          return -1;
        lane = at[0];
      }
      if (joins(user))
        llvm::for_each(user->getResults(), follow);
    }
    if (Operation *def = x.getDefiningOp(); joins(def))
      llvm::for_each(def->getOperands(), follow);
  }
  return lane;
}

// Where a loop makes `v`, what each trip yields of it pinned to `enc`: the loop then carries `v` in that layout, where
// remove-layout-conversions would leave the loop's own and convert after it.
void pinYields(Value v, Attribute enc) {
  while (auto cvt = v.getDefiningOp<ConvertLayoutOp>())
    v = cvt.getSrc();
  auto loop = v.getDefiningOp<scf::ForOp>();
  if (!loop)
    return;
  Operation *yield = loop.getBody()->getTerminator();
  OpOperand &o = yield->getOpOperand(cast<OpResult>(v).getResultNumber());
  pinYields(o.get(), enc);
  OpBuilder b(yield);
  Attribute old = cast<RankedTensorType>(o.get().getType()).getEncoding();
  o.set(convertTo(b, yield->getLoc(), pin(b, yield->getLoc(), o.get(), enc), old));
}

// A short axis over many rows, held in the registers, is held outermost there: the reduce then adds
// whole register groups of rows, where held innermost each row is a group of its own.
Attribute reduceAcrossRows(Attribute enc, RankedTensorType t, int axis, unsigned lanes, unsigned groupBits) {
  auto bl = dyn_cast<BlockedEncodingAttr>(enc);
  if (!bl || !groupBits || bl.getThreadsPerWarp()[axis] != 1)
    return enc;
  int64_t group = groupBits / t.getElementTypeBitWidth();
  int64_t rows = t.getNumElements() / t.getShape()[axis] / lanes;
  if (t.getShape()[axis] >= group || rows < group)
    return enc;
  SmallVector<unsigned> order;
  for (unsigned d : bl.getOrder())
    if (d != unsigned(axis))
      order.push_back(d);
  order.push_back(unsigned(axis));
  return BlockedEncodingAttr::get(t.getContext(), bl.getSizePerThread(), bl.getThreadsPerWarp(),
                                  bl.getWarpsPerCTA(), order, bl.getCGALayout());
}

// The layout of a tile of `shape` held as `enc`, the axis of a reduce on the lanes, once its rows cross onto them: the
// first rows a lane holds take the lanes, and the axis their place.
Attribute rowsOnLanes(MLIRContext *ctx, ArrayRef<int64_t> shape, Attribute enc, unsigned lanes) {
  LinearLayout ll = toLinearLayout(shape, enc);
  auto bases = ll.getBases();
  auto &regs = bases[StringAttr::get(ctx, "register")], &lane = bases[StringAttr::get(ctx, "lane")];
  auto none = [](const std::vector<int32_t> &b) { return llvm::all_of(b, [](int32_t x) { return x == 0; }); };
  llvm::erase_if(regs, none);
  llvm::erase_if(lane, none);
  size_t n = llvm::Log2_32(lanes);
  if (regs.size() < n)
    return {};
  std::vector<std::vector<int32_t>> rows(regs.begin(), regs.begin() + n);
  regs.erase(regs.begin(), regs.begin() + n);
  regs.insert(regs.begin(), lane.begin(), lane.end());
  lane = rows;
  return LinearEncodingAttr::get(ctx, LinearLayout(std::move(bases), ll.getOutDims(), ll.isSurjective()));
}

// Whether a lane's second register holds what is a step along `axis` from its first in `t`, or it has no second one.
bool stepsAlong(RankedTensorType t, int axis) {
  LinearLayout ll = toLinearLayout(t);
  auto registers = StringAttr::get(t.getContext(), "register");
  return !ll.getInDimSizeLog2(registers) || ll.getBasis(registers, 0)[axis];
}

// A reduce the lanes fold (foldsAcrossLanes) keeps its axis on the lanes when every lane rides it (a longer axis is split by
// splitLaneReduce first); any other takes the axis off them. Which dim the lanes take is the operand's to say, not the
// reduce's: a dot's that reads it too (dotLaneDim), else its memory's (minorDim), whose slot says a lane's order too. Rows
// that fill the lanes are then transposed onto them, but for a result every lane reads.
void anchorReduce(ReduceOp red, unsigned lanes, unsigned groupBits,
                  const ::pytorchsim::CrossLaneFolds &unit) {
  bool transposed = false;
  Attribute inSlot;
  Value whole = red.getOperand(0);
  // Rows that leave lanes idle, for a reduce the lanes do not fold: its axis goes onto the lanes all
  // the same, each lane reduces what it holds of the axis first, and only the lanes' partials leave
  // them -- a few rows of the whole axis would otherwise sit in a few lanes, or one.
  {
    auto t = cast<RankedTensorType>(red.getOperand(0).getType());
    int rank = t.getRank(), axis = red.getAxis();
    int64_t rows = 1;
    for (int d = 0; d < rank; ++d)
      if (d != axis)
        rows *= t.getShape()[d];
    Attribute onLanes = axisOnLanes(red.getContext(), rank, axis, lanes), slot;
    int row = rank - 1 - (axis == rank - 1), kept = -1;
    Value tile = red.getOperand(0);
    transposed = rank > 1 && t.getShape()[axis] != 1 && t.getShape()[row] >= int64_t(lanes) && foldsAcrossLanes(red, unit) &&
                 dotLaneDim(tile) < 0 && minorDim(tile, axis, lanes, slot, kept) == axis &&
                 !(kept >= 0 && !foldsIntoArgument(red) && readRowsOverLanes(tile, kept, axis, lanes)) &&
                 !reaches(red.getResult().front(), [](Operation *op) { return isa<BroadcastOp>(op); });
    if (transposed && slot && laneDims(t.cloneWithEncoding(slot)) == SmallVector<int>{axis})
      onLanes = inSlot = slot;
    if (transposed)
      pinYields(tile, onLanes);
    bool idle = !foldsAcrossLanes(red, unit) && rows < int64_t(lanes) && t.getShape()[axis] > int64_t(lanes);
    splitLaneReduce(red, lanes, transposed || idle ? onLanes : Attribute());
  }
  auto t = cast<RankedTensorType>(red.getOperand(0).getType());
  int rank = t.getRank(), axis = red.getAxis();
  auto shape = t.getShape();
  Attribute enc = t.getEncoding();
  SmallVector<int> on = laneDims(t);
  bool keep = false;
  // A reduce off the dim a dot laid across the lanes reads the product as the dot made it, when that dim
  // fills as many lanes as the layout the reduce came with: each lane folds what it holds, and nothing moves.
  Attribute product = transposed ? Attribute() : anchoredLayout(red.getOperand(0), /*reshapes=*/true);
  if (product) {
    SmallVector<int> at = laneDims(t.cloneWithEncoding(product));
    int64_t rows = 1;
    for (int d : on)
      if (d != axis)
        rows *= shape[d];
    if (at.size() == 1 && at[0] != axis && !(on.size() == 1 && on[0] == at[0]) &&
        std::min<int64_t>(shape[at[0]], lanes) >= std::min<int64_t>(rows, lanes)) {
      enc = product;
      on = at;
      keep = true;
    }
  }
  if (transposed) {
    int row = rank - 1 - (axis == rank - 1);
    OpBuilder b(red);
    Attribute held = axisOnLanes(red.getContext(), rank, axis, lanes);
    enc = axisOnLanes(red.getContext(), rank, row, lanes);
    if (inSlot) {
      Attribute made = red.getOperand(0) == whole ? inSlot : madeLayout(red.getOperand(0));
      if (Attribute turned = rowsOnLanes(red.getContext(), shape, made, lanes)) {
        held = made;
        enc = turned;
      }
    }
    red->setOperand(0, pin(b, red.getLoc(), red.getOperand(0), held));
    on = {row};
    keep = true;
  }
  int read = product || keep || shape[axis] == 1 ? -1 : dotLaneDim(red.getOperand(0));
  Attribute slot;
  int kept = -1;
  int minor = read >= 0 ? read : keep || shape[axis] == 1 ? -1 : minorDim(red.getOperand(0), axis, lanes, slot, kept);
  if (minor == axis && kept >= 0 && !foldsIntoArgument(red) && readRowsOverLanes(red.getOperand(0), kept, axis, lanes))
    minor = kept;
  if (minor == axis && foldsAcrossLanes(red, unit)) {
    enc = slot && laneDims(t.cloneWithEncoding(slot)) == SmallVector<int>{axis} ? slot
          : read == axis                                                         ? laneLayoutOf(t, axis, lanes)
                                                                                 : axisOnLanes(red.getContext(), rank, axis, lanes);
    on = {axis};
    keep = true;
  }
  bool turn = minor >= 0 && minor != axis && !(on.size() == 1 && on[0] == minor);
  keep |= minor >= 0 && minor != axis && !turn;
  if (!keep && !turn && foldsAcrossLanes(red, unit)) {
    Attribute made = madeLayout(red.getOperand(0));
    for (Attribute a : {product, made, enc}) {
      if (!a || keep)
        continue;
      SmallVector<int> at = laneDims(t.cloneWithEncoding(a));
      bool alone = llvm::none_of(llvm::seq(rank), [&](int d) { return d != axis && shape[d] != 1; });
      if (at.size() == 1 && at[0] == axis && (shape[axis] <= int64_t(lanes) || alone)) {
        enc = a;
        on = at;
        keep = true;
      }
    }
  }
  // Rows that leave lanes idle: a reduce the lanes can fold whose other dims fill fewer lanes than
  // the machine has, and whose axis fills them, takes its axis onto the lanes -- as the v6e lays a
  // few rows' columns across its lanes and folds each row there.
  if (!keep && !turn && foldsAcrossLanes(red, unit) && !llvm::is_contained(on, axis) &&
      shape[axis] >= int64_t(lanes)) {
    int64_t rows = 1;
    for (int d : on)
      rows *= shape[d];
    Attribute made = madeLayout(red.getOperand(0));
    SmallVector<int> madeOn;
    if (made)
      madeOn = laneDims(t.cloneWithEncoding(made));
    if (rows < int64_t(lanes) && madeOn.size() == 1 && madeOn[0] == axis) {
      // made with the axis on the lanes already: read as it is made
      enc = made;
      on = {axis};
      keep = true;
    } else if (rows < int64_t(lanes)) {
      enc = axisOnLanes(red.getContext(), rank, axis, lanes);
      on = {axis};
      keep = true;
    }
  }
  if (turn || on.empty() || (llvm::is_contained(on, axis) && !keep)) {
    int wide = turn ? minor : -1;
    for (int d = 0; d < rank && wide < 0; ++d)
      if (d != axis && shape[d] != 1)
        wide = d;
    if (wide >= 0) {
      // Rows of the other axis on lanes, the reduced axis first among the registers so the
      // elements one lane reduces sit in consecutive registers.
      SmallVector<unsigned> tpw(rank, 1), wpc(rank, 1), order{unsigned(axis)};
      tpw[wide] = lanes;
      for (int d = rank - 1; d >= 0; --d)
        if (d != axis)
          order.push_back(d);
      enc = BlockedEncodingAttr::get(red.getContext(), SmallVector<unsigned>(rank, 1), tpw, wpc,
                                     order, CGAEncodingAttr::get1CTALayout(red.getContext(), rank));
    } else {
      int unit = axis;
      for (int d = 0; d < rank; ++d)
        if (d != axis) {
          unit = d;
          break;
        }
      enc = bankLayout(red.getContext(), shape, unit, lanes);
    }
  }
  if (!splitsKeptDimOffPowerOfTwo(red->getParentOfType<FuncOp>(), t, axis))
    enc = reduceAcrossRows(enc, t, axis, lanes, groupBits);
  // Read as a dot made it or as a slot holds it, where a lane has rows of another dim than the axis one after the other
  // there: a register of them is added to the next, and no lane gathers its rows by a stride.
  if (SmallVector<int> rows = laneDims(t.cloneWithEncoding(enc)); rows.size() == 1 && rows[0] != axis)
    for (Attribute held : {slotLayoutOf(red.getOperand(0)), product})
      if (held && laneDims(t.cloneWithEncoding(held)) == rows && !stepsAlong(t.cloneWithEncoding(held), axis))
        enc = held;
  // ROWS ON THE LANES ONE PER LANE, the reduce off them: held as runs instead when an address
  // reads them in runs (rowsPerLane). The reduce is the same in either -- each lane folds the
  // rows it holds.
  if (auto bl = dyn_cast<BlockedEncodingAttr>(enc)) {
    SmallVector<unsigned> spt(bl.getSizePerThread()), tpw(bl.getThreadsPerWarp());
    for (int d = 0; d < rank; ++d)
      if (d != axis && tpw[d] == lanes && spt[d] == 1)
        spt[d] = rowsPerLane(red->getParentOfType<FuncOp>(), d, shape[d], lanes);
    if (spt != SmallVector<unsigned>(bl.getSizePerThread()))
      enc = BlockedEncodingAttr::get(red.getContext(), spt, tpw, bl.getWarpsPerCTA(),
                                     bl.getOrder(), bl.getCGALayout());
  }
  if (minor >= 0)
    pinYields(red.getOperand(0), enc);
  OpBuilder b(red);
  for (OpOperand &o : red->getOpOperands())
    o.set(pin(b, red.getLoc(), o.get(), enc));
  if (rank == 1)
    return;
  for (unsigned i = 0; i < red->getNumResults(); ++i) {
    auto rt = cast<RankedTensorType>(red->getResult(i).getType());
    auto want = rt.cloneWithEncoding(
        SliceEncodingAttr::get(red.getContext(), axis, cast<DistributedEncodingTrait>(enc)));
    retypeResult(red, i, want);
  }
}

void anchorScan(ScanOp scan, unsigned lanes) {
  auto t = cast<RankedTensorType>(scan.getOperand(0).getType());
  int axis = scan.getAxis();
  int64_t n = t.getShape()[axis];
  if (n <= lanes || n % lanes || !llvm::is_contained(laneDims(t), axis))
    return;
  SmallVector<unsigned> spt(t.getRank(), 1);
  spt[axis] = lanes;
  Attribute enc = blocked(scan.getContext(), spt, axis, lanes);
  OpBuilder b(scan);
  for (OpOperand &o : scan->getOpOperands())
    o.set(pin(b, scan.getLoc(), o.get(), enc));
  for (unsigned i = 0; i < scan->getNumResults(); ++i)
    retypeResult(scan, i, cast<RankedTensorType>(scan->getResult(i).getType()).cloneWithEncoding(enc));
}

void anchorReorderReshape(ReshapeOp op) {
  if (!op.getAllowReorder())
    return;
  auto src = op.getSrc().getType();
  auto dst = op.getType();
  auto *infer = dyn_cast<DialectInferLayoutInterface>(&src.getEncoding().getDialect());
  Attribute inPlace;
  if (!infer || failed(infer->inferReshapeOpEncoding(src.getShape(), src.getEncoding(),
                                                     dst.getShape(), inPlace,
                                                     op.getAllowReorder(), op.getLoc())))
    return;
  retypeResult(op, 0, dst.cloneWithEncoding(inPlace));
}

void anchorCat(CatOp op) {
  auto src = cast<RankedTensorType>(op.getLhs().getType());
  if (!isa_and_nonnull<DistributedEncodingTrait>(src.getEncoding()) ||
      llvm::any_of(src.getShape(), [](int64_t n) { return !llvm::isPowerOf2_64(n); }))
    return;
  MLIRContext *ctx = op.getContext();
  LinearLayout ll = toLinearLayout(src);
  auto bases = ll.getBases();
  std::vector<int32_t> half(src.getRank(), 0);
  half[0] = src.getShape()[0];
  bases[StringAttr::get(ctx, "register")].push_back(half);
  auto outDims = ll.getOutDims();
  outDims[0].second *= 2;
  auto enc = LinearEncodingAttr::get(ctx, LinearLayout(std::move(bases), outDims,
                                                       true));

  Value r = op.getResult();
  Type old = r.getType();
  r.setType(op.getType().cloneWithEncoding(enc));
  OpBuilder b(op);
  b.setInsertionPointAfter(op);
  Value pinned = pin(b, op.getLoc(), r, enc);
  Value back = convertTo(b, op.getLoc(), pinned, cast<RankedTensorType>(old).getEncoding());
  r.replaceAllUsesExcept(back, pinned.getDefiningOp());
}

// A layout a kernel named for a tile of `op` (a vcix, a layout_constraint), or a refusal when this
// machine cannot take it: one warp of exactly its lanes, one CTA, the tile's rank.
FailureOr<BlockedEncodingAttr> kernelLayout(Operation *op, Attribute layout, Value tile, unsigned lanes) {
  auto enc = dyn_cast_or_null<BlockedEncodingAttr>(layout);
  if (!enc) {
    op->emitError("pytorchsim-anchor-layouts: a ")
        << op->getName() << " layout is a #ttg.blocked encoding, got " << layout;
    return failure();
  }
  unsigned rank = cast<RankedTensorType>(tile.getType()).getRank();
  unsigned threads = product(enc.getThreadsPerWarp());
  if (enc.getRank() != rank || threads != lanes || product(enc.getWarpsPerCTA()) != 1 ||
      enc.getCGALayout() != CGAEncodingAttr::get1CTALayout(op->getContext(), rank)) {
    op->emitError("pytorchsim-anchor-layouts: the ") << op->getName() << " layout "
        << enc << " is not one this machine can take: it has " << lanes
        << " lanes in one warp and one CTA, and the layout puts " << threads
        << " threads in a warp, " << product(enc.getWarpsPerCTA()) << " warps in a CTA, rank "
        << enc.getRank() << " on a rank-" << rank << " tile";
    return failure();
  }
  return enc;
}

// A kernel's layout_constraint in the encoding it names, the uses after it in the layout they had: the
// converts on both sides keep the types; remove-layout-conversions propagates from it and drops them.
LogicalResult anchorConstraint(::pytorchsim::external::LayoutConstraintOp op, unsigned lanes) {
  FailureOr<BlockedEncodingAttr> enc = kernelLayout(op, op.getLayout(), op.getSrc(), lanes);
  if (failed(enc))
    return failure();
  auto old = cast<RankedTensorType>(op.getType());
  OpBuilder b(op);
  op.getSrcMutable().set(convertTo(b, op.getLoc(), op.getSrc(), *enc));
  op.getResult().setType(old.cloneWithEncoding(*enc));
  b.setInsertionPointAfter(op);
  Value back = convertTo(b, op.getLoc(), op.getResult(), old.getEncoding());
  op.getResult().replaceAllUsesExcept(back, back.getDefiningOp());
  return success();
}

// Each operand of a vcix pinned to the layout the kernel named for it, its result to its own.
LogicalResult anchorVcix(::pytorchsim::external::VcixOp op, unsigned lanes) {
  SmallVector<BlockedEncodingAttr> encs;
  for (auto [layout, a] : llvm::zip(op.getLayouts(), op.getArgs())) {
    FailureOr<BlockedEncodingAttr> enc = kernelLayout(op, layout, a, lanes);
    if (failed(enc))
      return failure();
    encs.push_back(*enc);
  }
  Value r = op.getResult();
  FailureOr<BlockedEncodingAttr> out;
  if (r && failed(out = kernelLayout(op, op.getOutLayoutAttr(), r, lanes)))
    return failure();
  OpBuilder b(op);
  for (auto [o, enc] : llvm::zip(op.getArgsMutable(), encs))
    o.set(pin(b, op.getLoc(), o.get(), enc));
  if (!r)
    return success();
  Type old = r.getType();
  r.setType(cast<RankedTensorType>(old).cloneWithEncoding(*out));
  b.setInsertionPointAfter(op);
  Value pinned = pin(b, op.getLoc(), r, *out);
  Value back = convertTo(b, op.getLoc(), pinned, cast<RankedTensorType>(old).getEncoding());
  r.replaceAllUsesExcept(back, pinned.getDefiningOp());
  return success();
}

LogicalResult refuseWhatPropagationNeverFinishes(ModuleOp mod) {
  WalkResult r = mod.walk([](scf::ForOp loop) {
    bool rank3 = llvm::any_of(loop.getRegionIterArgs(), [](Value v) {
      auto t = dyn_cast<RankedTensorType>(v.getType());
      return t && t.getRank() >= 3;
    });
    if (!rank3)
      return WalkResult::advance();
    WalkResult inner = loop.getBody()->walk([](TransOp t) {
      return t.getType().getRank() >= 3 ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (inner.wasInterrupted()) {
      loop.emitError("pytorchsim-anchor-layouts: a loop carrying a rank-3 tile with a tt.trans in "
                     "its body -- remove-layout-conversions does not terminate on this shape");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(r.wasInterrupted());
}

}

class TritonGPUPyTorchSimAnchorLayoutsPass
    : public impl::TritonGPUPyTorchSimAnchorLayoutsBase<TritonGPUPyTorchSimAnchorLayoutsPass> {
public:
  using TritonGPUPyTorchSimAnchorLayoutsBase::TritonGPUPyTorchSimAnchorLayoutsBase;
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    mod->setAttr("ttg.global-access-any-layout", UnitAttr::get(mod.getContext()));
    if (failed(refuseWhatPropagationNeverFinishes(mod)))
      return signalPassFailure();
    unsigned lanes = TritonGPUDialect::getThreadsPerWarp(mod);
    FailureOr<::pytorchsim::CrossLaneFolds> unit = ::pytorchsim::crossLaneFoldsOf(targetDialect);
    if (failed(unit)) {
      mod.emitError() << "target " << targetDialect << " is no registered target's dialect";
      return signalPassFailure();
    }
    SmallVector<Operation *> accesses;
    mod.walk([&](Operation *op) {
      if (isa<LoadOp, StoreOp>(op))
        accesses.push_back(op);
    });
    for (Operation *&op : accesses) {
      if (auto load = dyn_cast<LoadOp>(op); load && scratchpadArgumentOf(op))
        op = loadOnce(load);
      anchorScratchpadAccess(op, lanes);
    }
    SmallVector<DotOp> dots;
    SmallVector<LoadOp> loads;
    SmallVector<ReduceOp> reduces;
    SmallVector<ReshapeOp> reshapes;
    SmallVector<ScanOp> scans;
    SmallVector<CatOp> cats;
    SmallVector<::pytorchsim::external::VcixOp> vcixes;
    SmallVector<::pytorchsim::external::LayoutConstraintOp> constraints;
    mod.walk([&](Operation *op) {
      if (auto v = dyn_cast<::pytorchsim::external::VcixOp>(op))
        vcixes.push_back(v);
      if (auto c = dyn_cast<::pytorchsim::external::LayoutConstraintOp>(op))
        constraints.push_back(c);
      if (auto c = dyn_cast<CatOp>(op); c && isa<RankedTensorType>(c.getType()))
        cats.push_back(c);
      if (auto sc = dyn_cast<ScanOp>(op); sc && isa<RankedTensorType>(sc.getOperand(0).getType()))
        scans.push_back(sc);
      if (auto l = dyn_cast<LoadOp>(op))
        loads.push_back(l);
      if (auto d = dyn_cast<DotOp>(op))
        dots.push_back(d);
      else if (auto r = dyn_cast<ReduceOp>(op);
               r && isa<RankedTensorType>(r.getOperand(0).getType()))
        reduces.push_back(r);
      else if (auto s = dyn_cast<ReshapeOp>(op))
        reshapes.push_back(s);
    });
    for (::pytorchsim::external::LayoutConstraintOp c : constraints)
      if (failed(anchorConstraint(c, lanes)))
        return signalPassFailure();
    for (::pytorchsim::external::VcixOp v : vcixes)
      if (failed(anchorVcix(v, lanes)))
        return signalPassFailure();
    TurnedDots turned;
    for (DotOp d : dots)
      isTurned(d, lanes, turned);
    for (DotOp d : dots)
      anchorDot(d, lanes, turned.lookup(d));
    for (LoadOp l : loads)
      anchorLoad(l, lanes);
    for (ReshapeOp s : reshapes)
      anchorReorderReshape(s);
    for (CatOp c : cats)
      anchorCat(c);
    for (ReduceOp r : reduces)
      anchorReduce(r, lanes, groupBits, *unit);
    for (ScanOp sc : scans)
      anchorScan(sc, lanes);
    for (Operation *op : accesses)
      if (auto store = dyn_cast<StoreOp>(op))
        layOutDramStore(store, lanes);
  }
};

class TritonGPUPyTorchSimStripPinsPass
    : public impl::TritonGPUPyTorchSimStripPinsBase<TritonGPUPyTorchSimStripPinsPass> {
public:
  void runOnOperation() override {
    SmallVector<::pytorchsim::external::LayoutConstraintOp> pins;
    getOperation().walk([&](::pytorchsim::external::LayoutConstraintOp p) { pins.push_back(p); });
    for (::pytorchsim::external::LayoutConstraintOp p : pins) {
      p.getResult().replaceAllUsesWith(p.getSrc());
      p->erase();
    }
  }
};

}
}
}
