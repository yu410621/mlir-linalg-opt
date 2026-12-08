#include "TGraph/TGraphPasses.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::tgraph {
#define GEN_PASS_DEF_LINALGTILEANDFUSEPASS
#include "TGraph/TGraphPasses.h.inc"

namespace {

struct LinalgTileAndFusePass
    : public impl::LinalgTileAndFusePassBase<LinalgTileAndFusePass> {
  using impl::LinalgTileAndFusePassBase<
      LinalgTileAndFusePass>::LinalgTileAndFusePassBase;

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = &getContext();

    // =========================================================================
    // Step 1：逐元素算子融合（Elementwise Fusion）
    // 将相邻的 Bias Add 与 ReLU 两个 linalg.generic 合并为单个 linalg.generic！
    // 控制策略：仅当上游生产者只有一个消费者（hasOneUse）时融合，避免重复计算。
    // =========================================================================
    if (fuseElementwise) {
      RewritePatternSet fusionPatterns(ctx);
      linalg::ControlFusionFn controlFn = [](OpOperand *fusedOperand) {
        Operation *producer = fusedOperand->get().getDefiningOp();
        return producer && producer->hasOneUse();
      };
      linalg::populateElementwiseOpsFusionPatterns(fusionPatterns, controlFn);
      if (failed(applyPatternsGreedily(funcOp, std::move(fusionPatterns)))) {
        signalPassFailure();
        return;
      }
    }

    int64_t tileM = 16;
    int64_t tileN = 16;
    if (tileSizes.size() >= 2) {
      tileM = tileSizes[0];
      tileN = tileSizes[1];
    }
    if (tileM <= 0 || tileN <= 0)
      return;

    // =========================================================================
    // Step 2：定位计算链最末端的 2D 根消费者（Root Consumer）
    // 例如 MatMul -> (Fused BiasAdd + ReLU)，末端根消费者就是融合后的 generic。
    // =========================================================================
    TilingInterface rootConsumer;
    funcOp.walk([&](linalg::LinalgOp linalgOp) {
      if (!linalgOp.hasPureTensorSemantics())
        return;
      if (linalgOp.getNumLoops() < 2)
        return;
      if (isa<linalg::FillOp>(linalgOp.getOperation()))
        return;
      if (auto ti = dyn_cast<TilingInterface>(linalgOp.getOperation()))
        rootConsumer = ti;
    });

    if (!rootConsumer)
      return;

    // =========================================================================
    // Step 3：按 [tileM, tileN] 切分根消费者，并顺着 SSA 切片自动把上游生产者
    // （linalg.matmul 与 linalg.fill）拉进同一个双层 scf.for 循环体内！
    // =========================================================================
    IRRewriter rewriter(ctx);
    scf::SCFTilingOptions tilingOpts;
    SmallVector<OpFoldResult> spatialTiles = {rewriter.getIndexAttr(tileM),
                                              rewriter.getIndexAttr(tileN)};
    // 若根消费者本身就是带归约维的 matmul（无后置逐元素算子），先把归约维补 0，
    // 确保 linalg.fill 能合法融合进外层 (M, N) 循环！
    unsigned numConsumerLoops = rootConsumer.getLoopIteratorTypes().size();
    while (spatialTiles.size() < numConsumerLoops)
      spatialTiles.push_back(rewriter.getIndexAttr(0));
    tilingOpts.setTileSizes(spatialTiles);

    scf::SCFTileAndFuseOptions tileAndFuseOpts;
    tileAndFuseOpts.setTilingOptions(std::move(tilingOpts));

    FailureOr<scf::SCFTileAndFuseResult> fusedRes =
        scf::tileConsumerAndFuseProducersUsingSCF(rewriter, rootConsumer,
                                                  tileAndFuseOpts);
    if (failed(fusedRes)) {
      signalPassFailure();
      return;
    }

    for (auto [origVal, replVal] : fusedRes->replacements)
      rewriter.replaceAllUsesWith(origVal, replVal);

    if (rootConsumer->use_empty())
      rewriter.eraseOp(rootConsumer);

    // =========================================================================
    // Step 4：对融合进循环内的子块 linalg.matmul 继续切分归约维 K（[0, 0, tileK]）！
    // 使 A_tile [tileM, tileK] 与 B_tile [tileK, tileN] 全部装进 L1 数据缓存！
    // =========================================================================
    if (tileK > 0) {
      SmallVector<TilingInterface> innerMatmuls;
      for (Operation *op : fusedRes->tiledAndFusedOps) {
        if (isa<linalg::MatmulOp>(op)) {
          if (auto ti = dyn_cast<TilingInterface>(op))
            innerMatmuls.push_back(ti);
        }
      }
      for (TilingInterface mmOp : innerMatmuls) {
        scf::SCFTilingOptions kOpts;
        kOpts.setTileSizes({rewriter.getIndexAttr(0), rewriter.getIndexAttr(0),
                            rewriter.getIndexAttr(tileK)});
        FailureOr<scf::SCFTilingResult> kRes =
            scf::tileUsingSCF(rewriter, mmOp, kOpts);
        if (succeeded(kRes))
          rewriter.replaceOp(mmOp, kRes->replacements);
      }
    }

    // 触发一次贪婪清理，利用 Pure DCE 自动回收融合前遗留的旧未分块算子
    RewritePatternSet cleanupPatterns(ctx);
    if (failed(applyPatternsGreedily(funcOp, std::move(cleanupPatterns))))
      signalPassFailure();
  }
};

} // namespace
} // namespace mlir::tgraph