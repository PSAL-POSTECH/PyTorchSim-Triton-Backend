// pytorchsim-convert-triton-to-tritongpu: upstream's convert-triton-to-tritongpu (v3.8.0), copied, with this machine's
// default layout, a reshape's result inferred from its source, pytorchsim_extern.vcix typed as Triton's ops are, and four
// rewrites before it: remainders the masks drop, repeated elements loaded and reduced once, picked rows loaded over one axis.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/Triton/Transforms/FunctionTypeConversion.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "PyTorchSimExt/AnalysisStructured/PtrAnalysis.h"
#include "PyTorchSimExt/PyTorchSimGPUConversion.h"
#include "PyTorchSimExt/ScratchpadArguments.h"
#include "PyTorchSim/PyTorchSimDialect.h"
#include "PyTorchSim/PyTorchSimOps.h"
#include "PyTorchSim/PyTorchSimExternDialect.h"
#include "PyTorchSim/PyTorchSimExternOps.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Tools/LayoutUtils.h"

namespace mlir::triton {
#define GEN_PASS_DECL_PYTORCHSIMCONVERTTRITONTOTRITONGPU
#define GEN_PASS_DEF_PYTORCHSIMCONVERTTRITONTOTRITONGPU
#include "PyTorchSimExt/Passes.h.inc"
} // namespace mlir::triton

namespace {

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

// pass named attrs (e.g., tt.contiguity) from Triton to Triton
static void addNamedAttrs(Operation *op, DictionaryAttr dictAttrs) {
  for (const NamedAttribute attr : dictAttrs.getValue())
    if (!op->hasAttr(attr.getName()))
      op->setAttr(attr.getName(), attr.getValue());
}

template <class Op> struct GenericOpPattern : public OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> retTypes;
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      retTypes)))
      return failure();
    rewriter.replaceOpWithNewOp<Op>(op, retTypes, adaptor.getOperands(),
                                    op->getAttrs());

    return success();
  }
};

class ArithConstantPattern : public OpConversionPattern<arith::ConstantOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type retType = getTypeConverter()->convertType(op.getType());
    auto retShapedType = cast<ShapedType>(retType);
    auto value = dyn_cast<DenseElementsAttr>(adaptor.getValue());
    if (isa<RankedTensorType>(retShapedType)) {
      assert(value && "expected a dense elements attribute");
      // This is a hack. We just want to add encoding.
      value = value.reshape(retShapedType);
    }
    addNamedAttrs(rewriter.replaceOpWithNewOp<arith::ConstantOp>(
                      op, retShapedType, value),
                  adaptor.getAttributes());
    return success();
  }
};

void populateArithPatternsAndLegality(PyTorchSimGPUTypeConverter &typeConverter,
                                      RewritePatternSet &patterns,
                                      PyTorchSimGPUConversionTarget &target) {
  // --------------
  // Add legality and rewrite pattern rules for operations
  // from the Arith dialect. The basic premise is that
  // Arith operations require both inputs to have the same
  // non-null encoding
  // --------------
  MLIRContext *context = patterns.getContext();
  // TODO: there's probably a better way to avoid adding all ops one-by-one
  patterns.add<
      ArithConstantPattern, GenericOpPattern<arith::AddIOp>,
      GenericOpPattern<arith::SubIOp>, GenericOpPattern<arith::MulIOp>,
      GenericOpPattern<arith::DivUIOp>, GenericOpPattern<arith::DivSIOp>,
      GenericOpPattern<arith::CeilDivUIOp>,
      GenericOpPattern<arith::CeilDivSIOp>,
      GenericOpPattern<arith::FloorDivSIOp>, GenericOpPattern<arith::RemUIOp>,
      GenericOpPattern<arith::RemSIOp>, GenericOpPattern<arith::AndIOp>,
      GenericOpPattern<arith::OrIOp>, GenericOpPattern<arith::XOrIOp>,
      GenericOpPattern<arith::ShLIOp>, GenericOpPattern<arith::ShRUIOp>,
      GenericOpPattern<arith::ShRSIOp>, GenericOpPattern<arith::NegFOp>,
      // Floating point
      GenericOpPattern<arith::AddFOp>, GenericOpPattern<arith::SubFOp>,
      // MaxMin
      GenericOpPattern<arith::MaximumFOp>, GenericOpPattern<arith::MaxNumFOp>,
      GenericOpPattern<arith::MaxSIOp>, GenericOpPattern<arith::MaxUIOp>,
      GenericOpPattern<arith::MinimumFOp>, GenericOpPattern<arith::MinNumFOp>,
      GenericOpPattern<arith::MinSIOp>, GenericOpPattern<arith::MinUIOp>,
      // Floating point
      GenericOpPattern<arith::MulFOp>, GenericOpPattern<arith::DivFOp>,
      GenericOpPattern<arith::RemFOp>,
      // Cmp
      GenericOpPattern<arith::CmpIOp>, GenericOpPattern<arith::CmpFOp>,
      // Select
      GenericOpPattern<arith::SelectOp>,
      // Cast Ops
      GenericOpPattern<arith::TruncIOp>, GenericOpPattern<arith::TruncFOp>,
      GenericOpPattern<arith::ExtUIOp>, GenericOpPattern<arith::ExtSIOp>,
      GenericOpPattern<arith::ExtFOp>, GenericOpPattern<arith::SIToFPOp>,
      GenericOpPattern<arith::FPToSIOp>, GenericOpPattern<arith::FPToUIOp>,
      GenericOpPattern<arith::UIToFPOp>>(typeConverter, context);
}

void populateMathPatternsAndLegality(PyTorchSimGPUTypeConverter &typeConverter,
                                     RewritePatternSet &patterns,
                                     PyTorchSimGPUConversionTarget &target) {
  MLIRContext *context = patterns.getContext();
  // Rewrite rule
  patterns.add<GenericOpPattern<math::ExpOp>, GenericOpPattern<math::Exp2Op>,
               GenericOpPattern<math::FloorOp>, GenericOpPattern<math::CeilOp>,
               GenericOpPattern<math::CosOp>, GenericOpPattern<math::SinOp>,
               GenericOpPattern<math::LogOp>, GenericOpPattern<math::Log2Op>,
               GenericOpPattern<math::ErfOp>, GenericOpPattern<math::AbsFOp>,
               GenericOpPattern<math::AbsIOp>, GenericOpPattern<math::SqrtOp>,
               GenericOpPattern<math::RsqrtOp>, GenericOpPattern<math::FmaOp>>(
      typeConverter, context);
}

//
// Triton patterns
//
struct TritonExpandDimsPattern
    : public OpConversionPattern<triton::ExpandDimsOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ExpandDimsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Type retType = op.getType());
    RankedTensorType argType =
        cast<RankedTensorType>(adaptor.getSrc().getType());
    Attribute _argEncoding = argType.getEncoding();
    if (!_argEncoding)
      return failure();
    auto argEncoding = cast<triton::gpu::BlockedEncodingAttr>(_argEncoding);
    // return shape
    auto retShape = argType.getShape().vec();
    retShape.insert(retShape.begin() + op.getAxis(), 1);
    auto newRank = retShape.size();
    // return encoding
    auto retSizePerThread = llvm::to_vector(argEncoding.getSizePerThread());
    retSizePerThread.insert(retSizePerThread.begin() + op.getAxis(), 1);
    auto retThreadsPerWarp = to_vector(argEncoding.getThreadsPerWarp());
    retThreadsPerWarp.insert(retThreadsPerWarp.begin() + op.getAxis(), 1);
    auto retWarpsPerCTA = to_vector(argEncoding.getWarpsPerCTA());
    retWarpsPerCTA.insert(retWarpsPerCTA.begin() + op.getAxis(), 1);
    SmallVector<unsigned, 4> retOrder(retShape.size());
    std::iota(retOrder.begin(), retOrder.end(), 0);

    auto ctaLl = argEncoding.getCGALayout().getLinearLayout();
    auto kBlock = *ctaLl.getInDimNames().begin();
    auto *ctx = kBlock.getContext();
    auto newDim = standardOutDimNames(ctx, newRank)[newRank - 1];
    ctaLl *= LinearLayout::identity1D(1, kBlock, newDim);
    // Move last dim to op.getAxis(). nb is this a std::rotate?
    auto newOrder = to_vector(llvm::seq<int32_t>(newRank));
    for (int i = newRank - 1; i >= op.getAxis() + 1; --i) {
      std::swap(newOrder[i], newOrder[i - 1]);
    }
    ctaLl = transposeLinearLayout(ctaLl, newOrder);
    auto retCGALayout = CGAEncodingAttr::get(ctx, std::move(ctaLl));
    triton::gpu::BlockedEncodingAttr retEncoding =
        triton::gpu::BlockedEncodingAttr::get(getContext(), retSizePerThread,
                                              retThreadsPerWarp, retWarpsPerCTA,
                                              retOrder, retCGALayout);
    // convert operand to slice of return type
    Attribute newArgEncoding = triton::gpu::SliceEncodingAttr::get(
        getContext(), op.getAxis(), retEncoding);
    RankedTensorType newArgType = argType.cloneWithEncoding(newArgEncoding);
    // construct new op
    auto newSrc = triton::gpu::ConvertLayoutOp::create(
        rewriter, op.getLoc(), newArgType, adaptor.getSrc());
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::ExpandDimsOp>(
                      op, newSrc, adaptor.getAxis()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonDotPattern : public OpConversionPattern<triton::DotOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    RankedTensorType origType = op.getType();
    auto origShape = origType.getShape();
    auto typeConverter = getTypeConverter<PyTorchSimGPUTypeConverter>();
    int numWarps = typeConverter->getNumWarps();
    int threadsPerWarp = typeConverter->getThreadsPerWarp();
    int numCTAs = typeConverter->getNumCTAs();
    auto rank = origShape.size();
    SmallVector<unsigned> retSizePerThread(rank, 1);
    auto numElements = product<int64_t>(origShape);
    if (numElements / (numWarps * threadsPerWarp) >= 4) {
      retSizePerThread[rank - 1] = 2;
      retSizePerThread[rank - 2] = 2;
    }
    if (numElements / (numWarps * threadsPerWarp) >= 16) {
      retSizePerThread[rank - 1] = 4;
      retSizePerThread[rank - 2] = 4;
    }
    retSizePerThread[rank - 1] = std::min(
        retSizePerThread[rank - 1], static_cast<unsigned>(origShape[rank - 1]));
    retSizePerThread[rank - 2] = std::min(
        retSizePerThread[rank - 2], static_cast<unsigned>(origShape[rank - 2]));

    SmallVector<unsigned> retOrder(rank);
    for (unsigned i = 0; i < rank; ++i)
      retOrder[i] = rank - 1 - i;
    Attribute dEncoding = triton::gpu::BlockedEncodingAttr::get(
        getContext(), origShape, retSizePerThread, retOrder, numWarps,
        threadsPerWarp, numCTAs);
    RankedTensorType retType = origType.cloneWithEncoding(dEncoding);
    // a & b must be of smem layout
    auto aType = cast<RankedTensorType>(adaptor.getA().getType());
    auto bType = cast<RankedTensorType>(adaptor.getB().getType());
    Type aEltType = aType.getElementType();
    Type bEltType = bType.getElementType();
    Attribute aEncoding = aType.getEncoding();
    Attribute bEncoding = bType.getEncoding();
    if (!aEncoding || !bEncoding)
      return failure();
    Value a = adaptor.getA();
    Value b = adaptor.getB();
    Value c = adaptor.getC();
    if (!mlir::isa<triton::gpu::DotOperandEncodingAttr>(aEncoding)) {
      Attribute encoding = triton::gpu::DotOperandEncodingAttr::get(
          getContext(), 0, dEncoding, aEltType);
      auto dstType = aType.cloneWithEncoding(encoding);
      a = triton::gpu::ConvertLayoutOp::create(rewriter, a.getLoc(), dstType,
                                               a);
    }
    if (!mlir::isa<triton::gpu::DotOperandEncodingAttr>(bEncoding)) {
      Attribute encoding = triton::gpu::DotOperandEncodingAttr::get(
          getContext(), 1, dEncoding, bEltType);
      auto dstType = bType.cloneWithEncoding(encoding);
      b = triton::gpu::ConvertLayoutOp::create(rewriter, b.getLoc(), dstType,
                                               b);
    }
    c = triton::gpu::ConvertLayoutOp::create(rewriter, c.getLoc(), retType, c);

    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::DotOp>(
                      op, retType, a, b, c, adaptor.getInputPrecision(),
                      adaptor.getMaxNumImpreciseAcc()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonCatPattern : public OpConversionPattern<triton::CatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::CatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The cat op satisfy two conditions:
    // 1. output.numel = lhs.numel + rhs.numel
    // 2. output.total_elems_per_thread =
    // next_power_of_2(lhs.total_elems_per_thread + rhs.total_elems_per_thread)
    // For now, this behaves like generic, but this
    // will evolve when we add support for `can_reorder=False`.
    auto retType = cast<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getType()));
    auto retEncoding =
        cast<triton::gpu::BlockedEncodingAttr>(retType.getEncoding());
    auto lhsType = adaptor.getLhs().getType();
    auto rhsType = adaptor.getRhs().getType();
    auto lhsTotalElemsPerThread = triton::gpu::getTotalElemsPerThread(lhsType);
    auto rhsTotalElemsPerThread = triton::gpu::getTotalElemsPerThread(rhsType);
    auto retTotalElemsPerThread = triton::gpu::getTotalElemsPerThread(retType);
    auto retOrder = retEncoding.getOrder();
    auto retThreadsPerWarp = retEncoding.getThreadsPerWarp();
    auto retWarpsPerCTA = retEncoding.getWarpsPerCTA();
    // Get new retSizePerThread if ret elems per thread is not enough.
    // We have to round it up to the next power of 2 due to triton's tensor size
    // constraint.
    auto newRetTotalElemsPerThread =
        nextPowOf2(lhsTotalElemsPerThread + rhsTotalElemsPerThread);
    auto newRetSizePerThread = llvm::to_vector(retEncoding.getSizePerThread());
    newRetSizePerThread[retOrder[0]] *=
        newRetTotalElemsPerThread / retTotalElemsPerThread;
    triton::gpu::BlockedEncodingAttr newRetEncoding =
        triton::gpu::BlockedEncodingAttr::get(
            getContext(), newRetSizePerThread, retThreadsPerWarp,
            retWarpsPerCTA, retOrder, retEncoding.getCGALayout());
    auto newRetType = retType.cloneWithEncoding(newRetEncoding);
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::CatOp>(
                      op, newRetType, adaptor.getOperands()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonJoinOpPattern : public OpConversionPattern<triton::JoinOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(JoinOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    // Simply rely on type inference for this op.  (Notably, GenericOpPattern
    // does not do this, instead it assigns the default layout to the ins and
    // outs.)
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::JoinOp>(
                      op, adaptor.getLhs(), adaptor.getRhs()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonSplitOpPattern : public OpConversionPattern<triton::SplitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(SplitOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    auto src = adaptor.getSrc();
    auto srcTy = cast<RankedTensorType>(src.getType());
    auto srcEnc = dyn_cast<BlockedEncodingAttr>(srcTy.getEncoding());
    int rank = srcEnc.getOrder().size();
    auto typeConverter = getTypeConverter<PyTorchSimGPUTypeConverter>();

    // The operand to split must have:
    //  - a blocked layout, with
    //  - sizePerThread = 2 in the last dimension,
    //  - threadsPerWarp, warpsPerCTA, and CTAsPerCGA = 1 in the last dim, and
    //  - the last dimension minor.
    // If that's not the case, add a convert before the split.
    if (!srcEnc || srcEnc.getSizePerThread().back() != 2 ||
        srcEnc.getOrder().front() != rank - 1) {
      // If we take the default encoding for the op's result (i.e. post-split)
      // and add 1 to the end of each dim, that gives us what we want.  Other
      // than making a legal src encoding, our choice of layout doesn't matter;
      // it'll get fixed by RemoveLayoutConversions.
      auto defaultEnc = getDefaultBlockedEncoding(
          getContext(),
          cast<RankedTensorType>(op.getResult(0).getType()).getShape(),
          typeConverter->getNumWarps(), typeConverter->getThreadsPerWarp(),
          typeConverter->getNumCTAs());

      auto append = [&](ArrayRef<unsigned> vals, unsigned val) {
        SmallVector<unsigned> res(vals);
        res.push_back(val);
        return res;
      };
      auto prepend = [&](ArrayRef<unsigned> vals, unsigned val) {
        SmallVector<unsigned> res;
        res.push_back(val);
        res.append(vals.begin(), vals.end());
        return res;
      };

      auto layout = defaultEnc.getCGALayout().getLinearLayout();
      auto kBlock = StringAttr::get(getContext(), "block");
      auto newDim = standardOutDimNames(getContext(), rank)[rank - 1];
      layout *= LinearLayout::identity1D(1, kBlock, newDim);
      srcEnc = BlockedEncodingAttr::get(
          getContext(), append(defaultEnc.getSizePerThread(), 2),
          append(defaultEnc.getThreadsPerWarp(), 1),
          append(defaultEnc.getWarpsPerCTA(), 1),
          prepend(defaultEnc.getOrder(), rank - 1),
          CGAEncodingAttr::get(getContext(), std::move(layout)));
      srcTy = srcTy.cloneWithEncoding(srcEnc);
      src = ConvertLayoutOp::create(rewriter, op.getLoc(), srcTy, src);
    }

    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::SplitOp>(op, src),
                  adaptor.getAttributes());
    return success();
  }
};

// A reshape's result takes the encoding ReshapeOp::build infers from its source, reorder or
// not: the verifier accepts the converter's default only where it is a free view of the source,
// which this machine's default (every lane on the first axis) is not. Readers convert.
struct TritonReshapePattern : public OpConversionPattern<triton::ReshapeOp> {
  TritonReshapePattern(const TypeConverter &converter, MLIRContext *context)
      : OpConversionPattern(converter, context, /*benefit=*/2) {}

  LogicalResult
  matchAndRewrite(triton::ReshapeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcTy = cast<RankedTensorType>(adaptor.getSrc().getType());
    Attribute srcEnc = srcTy.getEncoding();
    if (!srcEnc)
      return failure();
    auto *iface = cast<DialectInferLayoutInterface>(&srcEnc.getDialect());
    Attribute dstEnc;
    if (failed(iface->inferReshapeOpEncoding(srcTy.getShape(), srcEnc,
                                             op.getType().getShape(), dstEnc,
                                             op.getAllowReorder(),
                                             op.getLoc())))
      return failure();
    auto retTy = RankedTensorType::get(op.getType().getShape(),
                                       op.getType().getElementType(), dstEnc);
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::ReshapeOp>(
                      op, retTy, adaptor.getSrc(), op.getAllowReorder(),
                      op.getEfficientLayout()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonTransPattern : public OpConversionPattern<TransOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TransOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value src = adaptor.getSrc();
    auto srcTy = cast<RankedTensorType>(src.getType());
    auto srcEnc = srcTy.getEncoding();
    if (!srcEnc)
      return failure();
    addNamedAttrs(rewriter.replaceOpWithNewOp<TransOp>(op, src, op.getOrder()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonBroadcastPattern
    : public OpConversionPattern<triton::BroadcastOp> {
  using OpConversionPattern::OpConversionPattern;

  // This creates a tensor with the new shape but the argument's layout
  LogicalResult
  matchAndRewrite(BroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = cast<RankedTensorType>(adaptor.getSrc().getType());
    auto srcEncoding = srcType.getEncoding();
    if (!srcEncoding)
      return failure();
    Type retType = op.getType().cloneWithEncoding(srcEncoding);
    // Type retType = this->getTypeConverter()->convertType(op.getType());
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::BroadcastOp>(
                      op, retType, adaptor.getOperands()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonReducePattern : public OpConversionPattern<triton::ReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newReduce = triton::ReduceOp::create(
        rewriter, op.getLoc(), adaptor.getOperands(), adaptor.getAxis());
    addNamedAttrs(newReduce, adaptor.getAttributes());

    auto &newCombineOp = newReduce.getCombineOp();
    rewriter.cloneRegionBefore(op.getCombineOp(), newCombineOp,
                               newCombineOp.end());
    rewriter.replaceOp(op, newReduce.getResult());
    return success();
  }
};

struct TritonScanPattern : public OpConversionPattern<triton::ScanOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ScanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newScan =
        triton::ScanOp::create(rewriter, op.getLoc(), adaptor.getOperands(),
                               adaptor.getAxis(), op.getReverse());
    addNamedAttrs(newScan, adaptor.getAttributes());

    auto &newCombineOp = newScan.getCombineOp();
    rewriter.cloneRegionBefore(op.getCombineOp(), newCombineOp,
                               newCombineOp.end());
    rewriter.replaceOp(op, newScan.getResult());
    return success();
  }
};

struct TritonMapElementwisePattern
    : public OpConversionPattern<triton::MapElementwiseOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::MapElementwiseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    SmallVector<Type> resultTys;
    auto err = converter->convertTypes(op.getResults().getType(), resultTys);
    if (failed(err)) {
      return err;
    }

    auto newMapOp = triton::MapElementwiseOp::create(
        rewriter, op.getLoc(), resultTys, adaptor.getOperands(), op.getPack());
    addNamedAttrs(newMapOp, adaptor.getAttributes());

    auto &newScalarOp = newMapOp.getScalarOp();
    rewriter.cloneRegionBefore(op.getScalarOp(), newScalarOp,
                               newScalarOp.end());
    rewriter.replaceOp(op, newMapOp.getResult());
    return success();
  }
};

void populateTritonPatterns(PyTorchSimGPUTypeConverter &typeConverter,
                            RewritePatternSet &patterns, unsigned numCTAs) {
  MLIRContext *context = patterns.getContext();
  patterns.insert< // TODO: view should have custom pattern that views the
                   // layout
      // clang-format off
      GenericOpPattern<triton::ReshapeOp>,
      GenericOpPattern<triton::BitcastOp>,
      GenericOpPattern<triton::FpToFpOp>,
      GenericOpPattern<triton::IntToPtrOp>,
      GenericOpPattern<triton::PtrToIntOp>,
      GenericOpPattern<triton::SplatOp>,
      GenericOpPattern<triton::UnsplatOp>,
      GenericOpPattern<triton::AddPtrOp>,
      TritonBroadcastPattern,
      TritonCatPattern,
      TritonJoinOpPattern,
      TritonSplitOpPattern,
      GenericOpPattern<triton::ClampFOp>,
      GenericOpPattern<triton::PreciseSqrtOp>,
      GenericOpPattern<triton::PreciseDivFOp>,
      GenericOpPattern<triton::MulhiUIOp>,
      GenericOpPattern<triton::ElementwiseInlineAsmOp>,
      TritonReducePattern,
      GenericOpPattern<triton::ReduceReturnOp>,
      TritonScanPattern,
      GenericOpPattern<triton::ScanReturnOp>,
      GenericOpPattern<triton::MakeRangeOp>,
      TritonExpandDimsPattern,
      TritonTransPattern,
      TritonDotPattern,
      TritonMapElementwisePattern,
      GatherScatterOpPattern<DescriptorGatherOp>,
      GatherScatterOpPattern<DescriptorScatterOp>,
      GenericOpPattern<triton::LoadOp>,
      GenericOpPattern<triton::StoreOp>,
      GenericOpPattern<triton::HistogramOp>,
      GenericOpPattern<triton::GatherOp>,
      GenericOpPattern<triton::ExternElementwiseOp>,
      GenericOpPattern<triton::PrintOp>,
      GenericOpPattern<triton::AssertOp>,
      GenericOpPattern<triton::AtomicCASOp>,
      GenericOpPattern<triton::AtomicRMWOp>,
      GenericOpPattern<triton::DescriptorLoadOp>,
      GenericOpPattern<triton::DescriptorStoreOp>,
      GenericOpPattern<triton::DescriptorReduceOp>,
      // this assumes the right layout will be set later for dot scaled.
      GenericOpPattern<triton::DotScaledOp>
      // clang-format on
      >(typeConverter, context);
}
//
// SCF patterns
//
// This is borrowed from ConvertForOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
struct SCFForPattern : public OpConversionPattern<scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;
  // Ref: ConvertForOpTypes
  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newOp =
        cast<scf::ForOp>(rewriter.cloneWithoutRegions(*op.getOperation()));
    rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(),
                                newOp.getRegion().end());

    // Now, update all the types.

    // Convert the types of block arguments within the given region. This
    // replaces each block with a new block containing the updated signature.
    // The entry block may have a special conversion if `entryConversion` is
    // provided. On success, the new entry block to the region is returned for
    // convenience. Otherwise, failure is returned.
    if (failed(rewriter.convertRegionTypes(&newOp.getRegion(),
                                           *getTypeConverter()))) {
      return rewriter.notifyMatchFailure(op, "could not convert body types");
    }
    // Change the clone to use the updated operands. We could have cloned with
    // a IRMapping, but this seems a bit more direct.
    newOp->setOperands(adaptor.getOperands());
    // Update the result types to the new converted types.
    SmallVector<Type> newResultTypes;
    for (Type type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
      if (!newType)
        return rewriter.notifyMatchFailure(op, "not a 1:1 type conversion");
      newResultTypes.push_back(newType);
    }
    for (auto t : llvm::zip(newOp.getResults(), newResultTypes))
      std::get<0>(t).setType(std::get<1>(t));

    rewriter.replaceOp(op, newOp.getResults());

    return success();
  }
};

// This is borrowed from ConvertFIfOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
class SCFIfPattern : public OpConversionPattern<scf::IfOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // TODO: Generalize this to any type conversion, not just 1:1.
    //
    // We need to implement something more sophisticated here that tracks which
    // types convert to which other types and does the appropriate
    // materialization logic.
    // For example, it's possible that one result type converts to 0 types and
    // another to 2 types, so newResultTypes would at least be the right size to
    // not crash in the llvm::zip call below, but then we would set the the
    // wrong type on the SSA values! These edge cases are also why we cannot
    // safely use the TypeConverter::convertTypes helper here.
    SmallVector<Type> newResultTypes;
    for (auto type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
      if (!newType)
        return rewriter.notifyMatchFailure(op, "not a 1:1 type conversion");
      newResultTypes.push_back(newType);
    }

    // See comments in the ForOp pattern for why we clone without regions and
    // then inline.
    scf::IfOp newOp =
        cast<scf::IfOp>(rewriter.cloneWithoutRegions(*op.getOperation()));
    rewriter.inlineRegionBefore(op.getThenRegion(), newOp.getThenRegion(),
                                newOp.getThenRegion().end());
    rewriter.inlineRegionBefore(op.getElseRegion(), newOp.getElseRegion(),
                                newOp.getElseRegion().end());

    // Update the operands and types.
    newOp->setOperands(adaptor.getOperands());
    for (auto t : llvm::zip(newOp.getResults(), newResultTypes))
      std::get<0>(t).setType(std::get<1>(t));
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

// This is borrowed from ConvertFIfOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
class SCFWhilePattern : public OpConversionPattern<scf::WhileOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *converter = getTypeConverter();
    assert(converter);
    SmallVector<Type> newResultTypes;
    if (failed(converter->convertTypes(op.getResultTypes(), newResultTypes)))
      return failure();

    auto newOp = scf::WhileOp::create(rewriter, op.getLoc(), newResultTypes,
                                      adaptor.getOperands());
    for (auto i : {0u, 1u}) {
      auto &dstRegion = newOp.getRegion(i);
      rewriter.inlineRegionBefore(op.getRegion(i), dstRegion, dstRegion.end());
      if (failed(rewriter.convertRegionTypes(&dstRegion, *converter)))
        return rewriter.notifyMatchFailure(op, "could not convert body types");
    }
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

class SCFConditionPattern : public OpConversionPattern<scf::ConditionOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(scf::ConditionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.modifyOpInPlace(op,
                             [&]() { op->setOperands(adaptor.getOperands()); });
    return success();
  }
};

void populateSCFPatterns(PyTorchSimGPUTypeConverter &typeConverter,
                         RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<GenericOpPattern<scf::YieldOp>, SCFForPattern, SCFIfPattern,
               SCFWhilePattern, SCFConditionPattern>(typeConverter, context);
}

// CF

class CFBranchPattern : public OpConversionPattern<cf::BranchOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::BranchOp op, cf::BranchOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    auto newOp = rewriter.replaceOpWithNewOp<cf::BranchOp>(
        op, op.getSuccessor(), adaptor.getOperands());
    if (failed(rewriter.convertRegionTypes(newOp.getSuccessor()->getParent(),
                                           *converter)))
      return failure();
    return success();
  }
};

class CFCondBranchPattern : public OpConversionPattern<cf::CondBranchOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::CondBranchOp op, cf::CondBranchOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    auto newOp = rewriter.replaceOpWithNewOp<cf::CondBranchOp>(
        op, adaptor.getCondition(), op.getTrueDest(),
        adaptor.getTrueDestOperands(), op.getFalseDest(),
        adaptor.getFalseDestOperands());
    addNamedAttrs(newOp, adaptor.getAttributes());

    if (failed(rewriter.convertRegionTypes(newOp.getTrueDest()->getParent(),
                                           *converter)))
      return failure();
    if (failed(rewriter.convertRegionTypes(newOp.getFalseDest()->getParent(),
                                           *converter)))
      return failure();
    return success();
  }
};

void populateCFPatterns(PyTorchSimGPUTypeConverter &typeConverter,
                        RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<CFCondBranchPattern, CFBranchPattern>(typeConverter, context);
}

// Whether every element of tile `v` along its dim `d` is the same value.
bool repeatsAlong(Value v, int d) {
  if (cast<RankedTensorType>(v.getType()).getShape()[d] == 1)
    return true;
  DenseElementsAttr constant;
  if (matchPattern(v, m_Constant(&constant)))
    return constant.isSplat();
  Operation *def = v.getDefiningOp();
  if (!def || isa<SplatOp>(def))
    return def != nullptr;
  if (auto wide = dyn_cast<BroadcastOp>(def))
    return repeatsAlong(wide.getSrc(), d);
  return def->hasTrait<OpTrait::Elementwise>() && def->getNumResults() == 1 &&
         llvm::all_of(def->getOperands(), [&](Value o) {
           return !isa<RankedTensorType>(o.getType()) || repeatsAlong(o, d);
         });
}

// Tile `v`, which repeats along each of `dims`, with one element along each.
Value narrowed(OpBuilder &b, Value v, ArrayRef<int> dims) {
  auto t = cast<RankedTensorType>(v.getType());
  SmallVector<int64_t> shape(t.getShape());
  for (int d : dims)
    shape[d] = 1;
  if (ArrayRef<int64_t>(shape) == t.getShape())
    return v;
  auto narrow = RankedTensorType::get(shape, t.getElementType());
  DenseElementsAttr constant;
  if (matchPattern(v, m_Constant(&constant)))
    return arith::ConstantOp::create(b, v.getLoc(), constant.resizeSplat(narrow));
  Operation *def = v.getDefiningOp();
  if (auto splat = dyn_cast<SplatOp>(def))
    return SplatOp::create(b, v.getLoc(), narrow, splat.getSrc());
  if (auto wide = dyn_cast<BroadcastOp>(def)) {
    Value src = narrowed(b, wide.getSrc(), dims);
    return src.getType() == narrow ? src : BroadcastOp::create(b, v.getLoc(), narrow, src).getResult();
  }
  IRMapping map;
  for (Value o : def->getOperands())
    if (isa<RankedTensorType>(o.getType()))
      map.map(o, narrowed(b, o, dims));
  Operation *made = b.clone(*def, map);
  made->getResult(0).setType(narrow);
  return made->getResult(0);
}

// The terms of mask `v`, a conjunction.
void termsOf(Value v, SmallVectorImpl<Value> &out) {
  if (auto both = v.getDefiningOp<arith::AndIOp>()) {
    termsOf(both.getLhs(), out);
    termsOf(both.getRhs(), out);
  } else {
    out.push_back(v);
  }
}

// A load that repeats elements, its pointer the same along some dims, reads each once and is broadcast, as XLA reads a
// broadcast's operand: the layouts then lay the elements read alone. The terms of its mask that differ along those
// dims alone become a select, for a scratchpad argument, whose elements are there whatever they say.
void loadRepeatedOnce(LoadOp load) {
  auto t = dyn_cast<RankedTensorType>(load.getType());
  if (!t || load.getIsVolatile())
    return;
  Value mask = load.getMask(), other = load.getOther();
  auto repeats = [&](Value v, int d) { return !v || repeatsAlong(v, d); };
  SmallVector<int> dims, repeated, read;
  for (int d = 0; d < t.getRank(); ++d) {
    if (t.getShape()[d] == 1)
      continue;
    (repeatsAlong(load.getPtr(), d) ? repeated : read).push_back(d);
    if (repeated.empty() || repeated.back() != d || !repeats(mask, d) || !repeats(other, d))
      continue;
    dims.push_back(d);
  }
  OpBuilder b(load);
  Location loc = load.getLoc();
  Value kept = mask, chosen;
  if (dims.size() < repeated.size() && mask && scratchpadArgumentOf(load) &&
      llvm::all_of(repeated, [&](int d) { return repeats(other, d); })) {
    SmallVector<Value> terms, ofRead, ofRepeats;
    termsOf(mask, terms);
    for (Value term : terms) {
      if (llvm::all_of(repeated, [&](int d) { return repeatsAlong(term, d); }))
        ofRead.push_back(term);
      else if (llvm::all_of(read, [&](int d) { return repeatsAlong(term, d); }))
        ofRepeats.push_back(term);
    }
    if (ofRead.size() + ofRepeats.size() == terms.size()) {
      auto all = [&](ArrayRef<Value> of) {
        Value out;
        for (Value term : of)
          out = out ? arith::AndIOp::create(b, loc, out, term).getResult() : term;
        return out;
      };
      kept = all(ofRead);
      chosen = all(ofRepeats);
      dims = repeated;
    }
  }
  if (dims.empty())
    return;
  auto once = [&](Value v) { return v ? narrowed(b, v, dims) : Value(); };
  Value made = LoadOp::create(b, loc, once(load.getPtr()), once(kept), kept ? once(other) : Value(), load.getCache(),
                              load.getEvict(), load.getIsVolatile());
  Value out = BroadcastOp::create(b, loc, t, made);
  if (chosen && other)
    out = arith::SelectOp::create(b, loc, chosen, out, other);
  load.replaceAllUsesWith(out);
  load.erase();
}

// A reduction of elements repeated along other axes reduces them once and broadcasts its result, as XLA reduces a
// broadcast's operand. The first axis stays: its elements are in different lanes, each of which has its own.
void reduceRepeatedOnce(ReduceOp reduce) {
  auto t = cast<RankedTensorType>(reduce.getSrcs().front().getType());
  int axis = reduce.getAxis();
  SmallVector<int> dims;
  for (int d = 1; d < t.getRank(); ++d)
    if (d != axis && t.getShape()[d] != 1 &&
        llvm::all_of(reduce.getSrcs(), [&](Value v) { return repeatsAlong(v, d); }))
      dims.push_back(d);
  if (dims.empty())
    return;
  OpBuilder b(reduce);
  IRMapping once;
  for (Value v : reduce.getSrcs())
    once.map(v, narrowed(b, v, dims));
  Operation *made = b.clone(*reduce, once);
  for (auto [was, now] : llvm::zip(reduce->getResults(), made->getResults())) {
    auto wide = cast<RankedTensorType>(was.getType());
    SmallVector<int64_t> shape(wide.getShape());
    for (int d : dims)
      shape[d - (d > axis)] = 1;
    now.setType(RankedTensorType::get(shape, wide.getElementType()));
    was.replaceAllUsesWith(BroadcastOp::create(b, reduce.getLoc(), wide, now));
  }
  reduce.erase();
}

// The axes longer than one that the loaded values `v` is computed from vary along: those of the rows an index picks.
void pickedAxes(Value v, SetVector<unsigned> &axes, DenseSet<Value> &seen) {
  Operation *def = v.getDefiningOp();
  if (!def || !seen.insert(v).second || !isa<RankedTensorType>(v.getType()))
    return;
  if (isa<LoadOp>(def)) {
    for (auto [d, n] : llvm::enumerate(cast<RankedTensorType>(v.getType()).getShape()))
      if (n != 1)
        axes.insert(d);
  } else if (def->hasTrait<OpTrait::Elementwise>() || isa<BroadcastOp>(def)) {
    for (Value o : def->getOperands())
      pickedAxes(o, axes, seen);
  }
}

// `v` with its axes `picked` as one, the first, and the others after it in their order: the sum, product or broadcast it
// is made of remade so, any other value reordered and reshaped.
Value withOneRowAxis(OpBuilder &b, Location loc, Value v, ArrayRef<unsigned> picked, ArrayRef<int64_t> tile) {
  auto type = cast<RankedTensorType>(v.getType());
  auto shape = type.getShape();
  bool varies = llvm::any_of(picked, [&](unsigned d) { return shape[d] != 1; });
  SmallVector<int32_t> order(picked.begin(), picked.end());
  SmallVector<int64_t> flat{1};
  for (unsigned d : picked)
    flat[0] *= varies ? tile[d] : 1;
  for (unsigned d = 0; d < shape.size(); ++d)
    if (!llvm::is_contained(picked, d)) {
      order.push_back(d);
      flat.push_back(shape[d]);
    }
  auto to = RankedTensorType::get(flat, type.getElementType());
  Operation *def = v.getDefiningOp();
  DenseElementsAttr constant;
  if (matchPattern(v, m_Constant(&constant)) && constant.isSplat())
    return arith::ConstantOp::create(b, loc, constant.resizeSplat(to));
  if (auto splat = dyn_cast_or_null<SplatOp>(def))
    return SplatOp::create(b, loc, to, splat.getSrc());
  if (auto wide = dyn_cast_or_null<BroadcastOp>(def)) {
    Value src = withOneRowAxis(b, loc, wide.getSrc(), picked, tile);
    return src.getType() == to ? src : BroadcastOp::create(b, loc, to, src).getResult();
  }
  if (isa_and_nonnull<AddPtrOp, BitcastOp, arith::AddIOp, arith::MulIOp, arith::ExtSIOp, arith::ExtUIOp, arith::AndIOp>(def)) {
    SmallVector<Value> operands;
    for (Value o : def->getOperands())
      operands.push_back(withOneRowAxis(b, loc, o, picked, tile));
    return b.create(loc, def->getName().getIdentifier(), operands, TypeRange{to})->getResult(0);
  }
  Value row = v;
  while (auto unit = row.getDefiningOp<ExpandDimsOp>())
    row = unit.getSrc();
  if (row != v && !varies && cast<RankedTensorType>(row.getType()).getRank() == 1) {
    unsigned at = llvm::find_if(flat, [](int64_t n) { return n != 1; }) - flat.begin();
    for (unsigned d = 0; d + 1 < flat.size(); ++d)
      row = ExpandDimsOp::create(b, loc, row, d < at ? 0 : d + 1);
    return row;
  }
  SmallVector<int64_t> whole(shape);
  for (unsigned d : picked)
    whole[d] = varies ? tile[d] : 1;
  if (ArrayRef<int64_t>(whole) != shape)
    v = BroadcastOp::create(b, loc, RankedTensorType::get(whole, type.getElementType()), v);
  if (!llvm::is_sorted(order))
    v = TransOp::create(b, loc, v, order);
  return ReshapeOp::create(b, loc, to, v, /*allowReorder=*/false);
}

// How many positions of the tile's axis `d`, `n` long, the mask `v` leaves from the first on, each of its terms an
// index of a range below a constant: `n` where it holds for the whole tile; none for another term or another axis.
std::optional<int64_t> keptAlong(Value v, unsigned d, int64_t n) {
  Operation *def = v.getDefiningOp();
  if (auto both = dyn_cast_or_null<arith::AndIOp>(def)) {
    auto lhs = keptAlong(both.getLhs(), d, n), rhs = keptAlong(both.getRhs(), d, n);
    return lhs && rhs ? std::optional(std::min(*lhs, *rhs)) : std::nullopt;
  }
  if (auto wide = dyn_cast_or_null<BroadcastOp>(def))
    return keptAlong(wide.getSrc(), d, n);
  auto below = dyn_cast_or_null<arith::CmpIOp>(def);
  DenseElementsAttr limit;
  if (!below || below.getPredicate() != arith::CmpIPredicate::slt ||
      !matchPattern(below.getRhs(), m_Constant(&limit)) || !limit.isSplat())
    return std::nullopt;
  Value index = below.getLhs();
  bool along = cast<RankedTensorType>(index.getType()).getDimSize(d) != 1;
  while (auto unit = index.getDefiningOp<ExpandDimsOp>())
    index = unit.getSrc();
  auto range = index.getDefiningOp<MakeRangeOp>();
  int64_t bound = limit.getSplatValue<APInt>().getSExtValue();
  if (!range || range.getStart() != 0)
    return std::nullopt;
  if (int64_t(range.getEnd()) <= bound)
    return n;
  return along && bound > 0 ? std::optional(bound) : std::nullopt;
}

// The mask of a tile of type `like` that leaves its first `kept` rows.
Value firstRows(OpBuilder &b, Location loc, RankedTensorType like, int64_t kept) {
  int64_t rows = like.getDimSize(0);
  auto type = RankedTensorType::get({rows}, b.getI32Type());
  Value index = MakeRangeOp::create(b, loc, type, 0, rows);
  for (int64_t d = 1; d < like.getRank(); ++d)
    index = ExpandDimsOp::create(b, loc, index, d);
  auto limits = DenseElementsAttr::get(cast<RankedTensorType>(index.getType()), int32_t(kept));
  Value end = arith::ConstantOp::create(b, loc, limits);
  Value mask = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, index, end);
  return BroadcastOp::create(b, loc, like.clone(b.getI1Type()), mask);
}

// A load whose rows an index picks along several axes of its tile, as a load of those rows along one axis and a view of
// it: XLA's gather takes a row an index too, and the axes a view split the rows into come after it. The tile's first
// axis, the lanes' in both, is the row axis's innermost; a mask of its outermost leaves the first rows. An index an
// element has no rows.
void gatherRowsOverOneAxis(ModuleOp mod) {
  mod.walk([](LoadOp load) {
    auto type = dyn_cast<RankedTensorType>(load.getType());
    if (!type)
      return;
    SetVector<unsigned> axes;
    DenseSet<Value> seen;
    pickedAxes(load.getPtr(), axes, seen);
    auto tile = type.getShape();
    SmallVector<unsigned> picked(axes.begin(), axes.end());
    llvm::sort(picked, std::greater<unsigned>());
    unsigned longer = llvm::count_if(tile, [](int64_t n) { return n != 1; });
    if (picked.size() < 2 || picked.size() == longer)
      return;
    int64_t outer = tile[picked.front()];
    std::optional<int64_t> kept = load.getMask() ? keptAlong(load.getMask(), picked.front(), outer) : outer;
    if (load.getMask() && kept == outer) {
      load.getOtherMutable().clear();
      load.getMaskMutable().clear();
    }
    OpBuilder b(load);
    Location loc = load.getLoc();
    IRMapping operands;
    for (Value o : load->getOperands())
      if (isa<RankedTensorType>(o.getType()))
        operands.map(o, withOneRowAxis(b, loc, o, picked, tile));
    if (Value mask = load.getMask(); mask && kept) {
      auto like = cast<RankedTensorType>(operands.lookup(load.getPtr()).getType());
      operands.map(mask, firstRows(b, loc, like, *kept * (like.getDimSize(0) / outer)));
    }
    Operation *rows = b.clone(*load, operands);
    SmallVector<int64_t> split;
    SmallVector<int32_t> from(tile.size());
    for (unsigned d : picked) {
      from[d] = split.size();
      split.push_back(tile[d]);
    }
    for (unsigned d = 0; d < tile.size(); ++d)
      if (!llvm::is_contained(picked, d)) {
        from[d] = split.size();
        split.push_back(tile[d]);
      }
    auto ptr = cast<RankedTensorType>(rows->getOperand(0).getType());
    rows->getResult(0).setType(ptr.clone(type.getElementType()));
    Value v = ReshapeOp::create(b, loc, RankedTensorType::get(split, type.getElementType()), rows->getResult(0),
                                /*allowReorder=*/false);
    if (!llvm::is_sorted(from))
      v = TransOp::create(b, loc, v, from);
    load.replaceAllUsesWith(v);
    load.erase();
  });
}

class ConvertTritonToTritonGPU
    : public triton::impl::PyTorchSimConvertTritonToTritonGPUBase<
          ConvertTritonToTritonGPU> {
public:
  using PyTorchSimConvertTritonToTritonGPUBase::PyTorchSimConvertTritonToTritonGPUBase;

  void runOnOperation() override {
    if (target.getValue().empty()) {
      mlir::emitError(
          getOperation().getLoc(),
          "'pytorchsim-convert-triton-to-tritongpu' requires 'target' option to be set");
      return signalPassFailure();
    }

    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();
    mlir::tts::PtrAnalysis::dropMaskedModulo(mod);
    SmallVector<LoadOp> loads;
    mod.walk([&](LoadOp load) { loads.push_back(load); });
    llvm::for_each(loads, loadRepeatedOnce);
    SmallVector<ReduceOp> reductions;
    mod.walk([&](ReduceOp reduce) { reductions.push_back(reduce); });
    llvm::for_each(reductions, reduceRepeatedOnce);
    gatherRowsOverOneAxis(mod);
    // type converter
    PyTorchSimGPUTypeConverter typeConverter(context, numWarps, threadsPerWarp,
                                         numCTAs, enableSourceRemat,
                                         /*pytorchsimDefaultLayout=*/true);
    PyTorchSimGPUConversionTarget target(*context, typeConverter);
    // rewrite patterns
    RewritePatternSet patterns(context);
    // add rules
    populateArithPatternsAndLegality(typeConverter, patterns, target);
    populateMathPatternsAndLegality(typeConverter, patterns, target);
    FuncArgRenamer renamer;
    populateFunctionTypeConversions(typeConverter, renamer, patterns);
    populateTritonPatterns(typeConverter, patterns, numCTAs);
    patterns.add<TritonReshapePattern>(typeConverter, context);
    // TODO: can we use
    //    mlir::scf::populateSCFStructurealTypeConversionsAndLegality(...) here?
    populateSCFPatterns(typeConverter, patterns);
    populateCFPatterns(typeConverter, patterns);
    patterns.insert<GenericOpPattern<ub::PoisonOp>>(typeConverter, context);
    patterns.insert<GenericOpPattern<::pytorchsim::external::VcixOp>,
                    GenericOpPattern<::pytorchsim::external::LayoutConstraintOp>>(typeConverter, context);

    Builder b(&getContext());
    mod->setAttr(AttrNumWarpsName, b.getI32IntegerAttr(numWarps));
    mod->setAttr(AttrNumThreadsPerWarp, b.getI32IntegerAttr(threadsPerWarp));
    mod->setAttr(AttrNumCTAsName, b.getI32IntegerAttr(numCTAs));
    mod->setAttr(AttrTargetName, b.getStringAttr(this->target.getValue()));

    if (failed(applyPartialConversion(mod, target, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace
