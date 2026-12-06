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

    // 情况 1：恒等转置 perm = [0, 1]，直接替换为原输入张量 x
    if (perm[0] == 0 && perm[1] == 1 &&
        op.getType() == op.getInput().getType()) {
      rewriter.replaceOp(op, op.getInput());
      return success();
    }

    // 情况 2：向上追溯 SSA 定义点（Def-Use 链），检查输入是否来自另一个 TransposeOp
    auto prevOp = op.getInput().getDefiningOp<TransposeOp>();
    if (!prevOp)
      return failure();

    // 组合两次置换：out[d0, d1] = prev[perm[0], perm[1]] = x[p1[perm[0]], p1[perm[1]]]
    ArrayRef<int64_t> p1 = prevOp.getPerm();
    SmallVector<int64_t, 2> composed = {p1[perm[0]], p1[perm[1]]};

    // 若组合后变成 [0, 1]（例如连续两次 [1, 0] 转置），直接抵消回原始输入 x！
    if (composed[0] == 0 && composed[1] == 1 &&
        op.getType() == prevOp.getInput().getType()) {
      // ⚠️ 面试重点：千万不要手动调用 rewriter.eraseOp(prevOp)！
      // 如果 prevOp 的结果还被别的算子共享使用，手动删它会直接导致编译器崩溃；
      // 如果没人再用它，由于 TransposeOp 声明了 Pure，GreedyPatternRewriteDriver 会自动把它 DCE 清理掉！
      rewriter.replaceOp(op, prevOp.getInput());
      return success();
    }

    // 若组合后仍是有效非恒等转置（如 [1, 0] 接 [0, 1]），合并为单次转置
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