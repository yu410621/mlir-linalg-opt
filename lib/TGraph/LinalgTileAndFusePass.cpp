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
// 将 linalg.matmul 泛化为 linalg.generic 并置换循环顺序 (M, N, K) -> (M, K, N)，
// 使最内层 j 循环沿行连续顺序访问 B[k, j] 与 C[i, j]，消除 4KB 列跨步组冲突并激活 AVX2 向量化。
static LogicalResult interchangeAllMatmulsToIkj(func::FuncOp funcOp,
                                                IRRewriter &rewriter) {
  SmallVector<linalg::MatmulOp> matmuls;
  funcOp.walk([&](linalg::MatmulOp mm) { matmuls.push_back(mm); });
  for (linalg::MatmulOp mm : matmuls) {
    rewriter.setInsertionPoint(mm);
    FailureOr<linalg::GenericOp> gen = linalg::generalizeNamedOp(rewriter, mm);
    if (failed(gen))
      return failure();
    FailureOr<linalg::GenericOp> swapped =
        linalg::interchangeGenericOp(rewriter, *gen, {0, 2, 1});
    if (failed(swapped))
      return failure();
  }
  return success();
}
struct LinalgTileAndFusePass
    : public impl::LinalgTileAndFusePassBase<LinalgTileAndFusePass> {
  using impl::LinalgTileAndFusePassBase<
      LinalgTileAndFusePass>::LinalgTileAndFusePassBase;
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = &getContext();
    IRRewriter rewriter(ctx);
    // Step 1: 单消费者逐元素算子融合（Bias Add + ReLU 合一）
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
    int64_t tileM = 0;
    int64_t tileN = 0;
    if (tileSizes.size() >= 2) {
      tileM = tileSizes[0];
      tileN = tileSizes[1];
    }
    if (tileM > 0 && tileN > 0) {
      if (fuseProducer) {
        // 模式 A（默认）：切分末端消费者并逆向融合 MatMul + Fill 进同一分块循环
        TilingInterface rootConsumer;
        funcOp.walk([&](linalg::LinalgOp linalgOp) {
          if (!linalgOp.hasPureTensorSemantics() || linalgOp.getNumLoops() < 2)
            return;
          if (isa<linalg::FillOp>(linalgOp.getOperation()))
            return;
          if (auto ti = dyn_cast<TilingInterface>(linalgOp.getOperation()))
            rootConsumer = ti;
        });
        if (rootConsumer) {
          scf::SCFTilingOptions tilingOpts;
          SmallVector<OpFoldResult> spatialTiles = {
              rewriter.getIndexAttr(tileM), rewriter.getIndexAttr(tileN)};
          unsigned numLoops = rootConsumer.getLoopIteratorTypes().size();
          while (spatialTiles.size() < numLoops)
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
          if (tileK > 0) {
            SmallVector<TilingInterface> innerMatmuls;
            for (Operation *op : fusedRes->tiledAndFusedOps) {
              if (isa<linalg::MatmulOp>(op))
                if (auto ti = dyn_cast<TilingInterface>(op))
                  innerMatmuls.push_back(ti);
            }
            for (TilingInterface mmOp : innerMatmuls) {
              scf::SCFTilingOptions kOpts;
              kOpts.setTileSizes({rewriter.getIndexAttr(0),
                                  rewriter.getIndexAttr(0),
                                  rewriter.getIndexAttr(tileK)});
              FailureOr<scf::SCFTilingResult> kRes =
                  scf::tileUsingSCF(rewriter, mmOp, kOpts);
              if (succeeded(kRes))
                rewriter.replaceOp(mmOp, kRes->replacements);
            }
          }
        }
      } else {
        // 模式 B（消融对照）：仅对 MatMul 做三维分块，不融合尾声算子
        SmallVector<TilingInterface> matmuls;
        funcOp.walk([&](linalg::MatmulOp mm) {
          if (mm.hasPureTensorSemantics())
            if (auto ti = dyn_cast<TilingInterface>(mm.getOperation()))
              matmuls.push_back(ti);
        });
        for (TilingInterface mmOp : matmuls) {
          scf::SCFTilingOptions opts3d;
          opts3d.setTileSizes({rewriter.getIndexAttr(tileM),
                               rewriter.getIndexAttr(tileN),
                               rewriter.getIndexAttr(tileK > 0 ? tileK : 0)});
          FailureOr<scf::SCFTilingResult> res =
              scf::tileUsingSCF(rewriter, mmOp, opts3d);
          if (failed(res)) {
            signalPassFailure();
            return;
          }
          rewriter.replaceOp(mmOp, res->replacements);
        }
      }
    }
    // Step 4: 可选 (i,j,k) -> (i,k,j) 循环交换
    if (interchangeIkj) {
      if (failed(interchangeAllMatmulsToIkj(funcOp, rewriter))) {
        signalPassFailure();
        return;
      }
    }
    RewritePatternSet cleanupPatterns(ctx);
    if (failed(applyPatternsGreedily(funcOp, std::move(cleanupPatterns))))
      signalPassFailure();
  }
};
} // namespace
} // namespace mlir::tgraph
