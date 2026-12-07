#include "TGraph/TGraphPasses.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StructuredOpsUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::tgraph {
#define GEN_PASS_DEF_CONVERTTGRAPHTOLINALGPASS
#include "TGraph/TGraphPasses.h.inc"

namespace {

static Value createEmptyTensorFor(OpBuilder &b, Location loc,
                                  RankedTensorType resType, Value dimSource0,
                                  int64_t srcAxis0, Value dimSource1,
                                  int64_t srcAxis1) {
  SmallVector<Value, 2> dynSizes;
  if (resType.isDynamicDim(0))
    dynSizes.push_back(tensor::DimOp::create(b, loc, dimSource0, srcAxis0));
  if (resType.isDynamicDim(1))
    dynSizes.push_back(tensor::DimOp::create(b, loc, dimSource1, srcAxis1));
  return tensor::EmptyOp::create(b, loc, resType.getShape(),
                                 resType.getElementType(), dynSizes);
}

struct MatMulOpLowering : public OpConversionPattern<MatMulOp> {
  using OpConversionPattern<MatMulOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(MatMulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resType = cast<RankedTensorType>(op.getType());
    Type elemType = resType.getElementType();

    Value empty = createEmptyTensorFor(rewriter, loc, resType, adaptor.getLhs(),
                                       0, adaptor.getRhs(), 1);
    Value zeroScalar =
        arith::ConstantOp::create(rewriter, loc, rewriter.getZeroAttr(elemType));
    Value zeroInit =
        linalg::FillOp::create(rewriter, loc, ValueRange{zeroScalar},
                               ValueRange{empty})
            .result();

    rewriter.replaceOpWithNewOp<linalg::MatmulOp>(
        op, TypeRange{resType}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{zeroInit});
    return success();
  }
};

struct AddOpLowering : public OpConversionPattern<AddOp> {
  using OpConversionPattern<AddOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AddOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *ctx = rewriter.getContext();
    auto resType = cast<RankedTensorType>(op.getType());
    auto rhsType = cast<RankedTensorType>(adaptor.getRhs().getType());

    Value empty = createEmptyTensorFor(rewriter, loc, resType, adaptor.getLhs(),
                                       0, adaptor.getLhs(), 1);

    AffineMap id2D = rewriter.getMultiDimIdentityMap(2);
    AffineMap rhsMap =
        (rhsType.getRank() == 2)
            ? id2D
            : AffineMap::get(/*dimCount=*/2, /*symbolCount=*/0,
                             {rewriter.getAffineDimExpr(1)}, ctx);

    SmallVector<AffineMap, 3> indexingMaps = {id2D, rhsMap, id2D};
    SmallVector<utils::IteratorType, 2> iterTypes(
        2, utils::IteratorType::parallel);

    rewriter.replaceOpWithNewOp<linalg::GenericOp>(
        op, TypeRange{resType}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{empty}, indexingMaps, iterTypes,
        [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
          Value sum = arith::AddFOp::create(b, bodyLoc, args[0], args[1]);
          linalg::YieldOp::create(b, bodyLoc, sum);
        });
    return success();
  }
};

struct ReluOpLowering : public OpConversionPattern<ReluOp> {
  using OpConversionPattern<ReluOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ReluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto resType = cast<RankedTensorType>(op.getType());
    int64_t rank = resType.getRank();
    Type elemType = resType.getElementType();

    SmallVector<Value> dynSizes;
    for (int64_t i = 0; i < rank; ++i) {
      if (resType.isDynamicDim(i))
        dynSizes.push_back(
            tensor::DimOp::create(rewriter, loc, adaptor.getInput(), i));
    }
    Value empty = tensor::EmptyOp::create(rewriter, loc, resType.getShape(),
                                          elemType, dynSizes);

    AffineMap idMap = rewriter.getMultiDimIdentityMap(rank);
    SmallVector<AffineMap, 2> indexingMaps = {idMap, idMap};
    SmallVector<utils::IteratorType> iterTypes(rank,
                                               utils::IteratorType::parallel);

    rewriter.replaceOpWithNewOp<linalg::GenericOp>(
        op, TypeRange{resType}, ValueRange{adaptor.getInput()},
        ValueRange{empty}, indexingMaps, iterTypes,
        [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
          Value zero = arith::ConstantOp::create(b, bodyLoc,
                                                 b.getZeroAttr(elemType));
          Value capped = arith::MaximumFOp::create(b, bodyLoc, args[0], zero);
          linalg::YieldOp::create(b, bodyLoc, capped);
        });
    return success();
  }
};

struct TransposeOpLowering : public OpConversionPattern<TransposeOp> {
  using OpConversionPattern<TransposeOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TransposeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    MLIRContext *ctx = rewriter.getContext();
    auto resType = cast<RankedTensorType>(op.getType());
    ArrayRef<int64_t> perm = op.getPerm();

    Value empty = createEmptyTensorFor(rewriter, loc, resType,
                                       adaptor.getInput(), perm[0],
                                       adaptor.getInput(), perm[1]);

    // 输出使用恒等映射 (d0, d1) -> (d0, d1) 保证按行连续顺序写入；
    // 输入使用逆置换映射，使 res[d0, d1] = input[invPerm[0], invPerm[1]]。
    SmallVector<int64_t, 2> invPerm(2);
    for (int64_t i = 0; i < 2; ++i)
      invPerm[perm[i]] = i;

    AffineMap inMap = AffineMap::get(
        2, 0,
        {rewriter.getAffineDimExpr(invPerm[0]),
         rewriter.getAffineDimExpr(invPerm[1])},
        ctx);
    AffineMap outMap = rewriter.getMultiDimIdentityMap(2);

    SmallVector<AffineMap, 2> indexingMaps = {inMap, outMap};
    SmallVector<utils::IteratorType, 2> iterTypes(
        2, utils::IteratorType::parallel);

    rewriter.replaceOpWithNewOp<linalg::GenericOp>(
        op, TypeRange{resType}, ValueRange{adaptor.getInput()},
        ValueRange{empty}, indexingMaps, iterTypes,
        [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
          linalg::YieldOp::create(b, bodyLoc, args[0]);
        });
    return success();
  }
};

struct ConvertTGraphToLinalgPass
    : public impl::ConvertTGraphToLinalgPassBase<ConvertTGraphToLinalgPass> {
  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    ConversionTarget target(*ctx);
    target.addLegalDialect<arith::ArithDialect, linalg::LinalgDialect,
                           tensor::TensorDialect, func::FuncDialect>();
    target.addIllegalDialect<TGraphDialect>();

    RewritePatternSet patterns(ctx);
    patterns.add<MatMulOpLowering, AddOpLowering, ReluOpLowering,
                 TransposeOpLowering>(ctx);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::tgraph