#include "TGraph/TGraphPasses.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::tgraph {
#define GEN_PASS_DEF_OPTIMIZETGRAPHPASS
#include "TGraph/TGraphPasses.h.inc"

namespace {

struct SimplifyTransposePattern : public OpRewritePattern<TransposeOp> {
  using OpRewritePattern<TransposeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(TransposeOp op,
                                PatternRewriter &rewriter) const override {
    ArrayRef<int64_t> perm = op.getPerm();

    // Fold identity permutation [0, 1] directly to the input tensor.
    if (perm[0] == 0 && perm[1] == 1 &&
        op.getType() == op.getInput().getType()) {
      rewriter.replaceOp(op, op.getInput());
      return success();
    }

    // Check whether the operand is produced by an upstream TransposeOp.
    auto prevOp = op.getInput().getDefiningOp<TransposeOp>();
    if (!prevOp)
      return failure();

    // Compose consecutive permutations: out[d0, d1] = x[p1[perm[0]], p1[perm[1]]].
    ArrayRef<int64_t> p1 = prevOp.getPerm();
    SmallVector<int64_t, 2> composed = {p1[perm[0]], p1[perm[1]]};

    if (composed[0] == 0 && composed[1] == 1 &&
        op.getType() == prevOp.getInput().getType()) {
      // Do not manually erase prevOp: it may still have other consumers in a
      // multi-use fan-out DAG. When unused, GreedyPatternRewriteDriver reclaims
      // it automatically via the Pure side-effect trait.
      rewriter.replaceOp(op, prevOp.getInput());
      return success();
    }

    rewriter.replaceOpWithNewOp<TransposeOp>(
        op, op.getType(), prevOp.getInput(),
        rewriter.getDenseI64ArrayAttr(composed));
    return success();
  }
};

struct OptimizeTGraphPass
    : public impl::OptimizeTGraphPassBase<OptimizeTGraphPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<SimplifyTransposePattern>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::tgraph
